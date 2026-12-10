#include "read_stat_function.hpp"
#include "register_documented.hpp"
#include "read_stat_types.hpp"

#include "duckdb/function/table_function.hpp"
#include "duckdb_compat.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/column/column_data_scan_states.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/parser/tableref/table_function_ref.hpp"

#include <exception>

extern "C" {
#include "readstat.h"
}

namespace duckdb {

namespace compat = statsduck::compat;

// ─── Format detection ───────────────────────────────────────────────────────────

static string DetectFormat(const string &path) {
	auto dot = path.rfind('.');
	if (dot == string::npos) {
		return "";
	}
	auto ext = StringUtil::Lower(path.substr(dot + 1));
	if (ext == "sas7bdat" || ext == "xpt" || ext == "sav" || ext == "zsav" || ext == "por" || ext == "dta") {
		return ext;
	}
	return "";
}

static readstat_error_t ParseWithFormat(readstat_parser_t *parser, const string &path, const string &format,
                                        void *ctx) {
	if (format == "sas7bdat") {
		return readstat_parse_sas7bdat(parser, path.c_str(), ctx);
	}
	if (format == "xpt") {
		return readstat_parse_xport(parser, path.c_str(), ctx);
	}
	if (format == "sav" || format == "zsav") {
		return readstat_parse_sav(parser, path.c_str(), ctx);
	}
	if (format == "por") {
		return readstat_parse_por(parser, path.c_str(), ctx);
	}
	if (format == "dta") {
		return readstat_parse_dta(parser, path.c_str(), ctx);
	}
	return READSTAT_ERROR_PARSE;
}

// ─── DuckDB FileSystem I/O handlers ─────────────────────────────────────────────
// Route ReadStat's file reads through DuckDB's VFS so that remote files
// (httpfs/s3), registered WASM file buffers, and other virtual file systems
// all work. The default unistd handlers call raw POSIX open()/read(),
// which bypass DuckDB's VFS and fail in WASM.

struct DuckDBIOContext {
	FileSystem *fs;
	unique_ptr<FileHandle> handle;
	idx_t file_size = 0;
	//! Where the next read starts.
	idx_t position = 0;
	//! The file is an XPT file, see EndAtNextDataset.
	bool is_xpt = false;
	//! Where the second dataset of an XPT file starts, 0 if none was met.
	idx_t next_dataset = 0;
	//! The first exception of a read or a seek, raised by ParseAndFree.
	std::exception_ptr exception;
	//! The last read got fewer bytes than it asked for, and not only blanks.
	bool ends_in_data = false;

	void KeepException() {
		if (!exception) {
			exception = std::current_exception();
		}
	}
};

static int DuckDBOpenHandler(const char *path, void *io_ctx_p) {
	auto &io_ctx = *static_cast<DuckDBIOContext *>(io_ctx_p);
	try {
		io_ctx.handle = io_ctx.fs->OpenFile(path, FileFlags::FILE_FLAGS_READ);
		io_ctx.file_size = static_cast<idx_t>(io_ctx.handle->GetFileSize());
		io_ctx.position = 0;
		return 0; // fake non-negative fd; ReadStat only checks for < 0
	} catch (...) {
		return -1;
	}
}

static int DuckDBCloseHandler(void *io_ctx_p) {
	auto &io_ctx = *static_cast<DuckDBIOContext *>(io_ctx_p);
	io_ctx.handle.reset();
	return 0;
}

static readstat_off_t DuckDBSeekHandler(readstat_off_t offset, readstat_io_flags_t whence, void *io_ctx_p) {
	auto &io_ctx = *static_cast<DuckDBIOContext *>(io_ctx_p);
	if (!io_ctx.handle) {
		return -1;
	}
	int64_t new_pos;
	switch (whence) {
	case READSTAT_SEEK_SET:
		new_pos = offset;
		break;
	case READSTAT_SEEK_CUR:
		new_pos = static_cast<int64_t>(io_ctx.position) + offset;
		break;
	case READSTAT_SEEK_END:
		new_pos = static_cast<int64_t>(io_ctx.file_size) + offset;
		break;
	default:
		return -1;
	}
	if (new_pos < 0) {
		return -1;
	}
	try {
		io_ctx.handle->Seek(static_cast<idx_t>(new_pos));
	} catch (...) {
		io_ctx.KeepException();
		return -1;
	}
	io_ctx.position = static_cast<idx_t>(new_pos);
	return static_cast<readstat_off_t>(new_pos);
}

static bool HasNonBlank(const char *data, idx_t len) {
	for (idx_t i = 0; i < len; i++) {
		if (data[i] != ' ') {
			return true;
		}
	}
	return false;
}

//! An XPT file consists of 80-byte records.
static constexpr idx_t XPT_RECORD = 80;

//! Whether a dataset of an XPT file starts at this position. Its first three records
//! have a fixed text. One of them alone could be the text of a cell.
static bool IsXptDataset(DuckDBIOContext &io_ctx, idx_t at) {
	char records[3 * XPT_RECORD];
	if (at + sizeof(records) > io_ctx.file_size) {
		return false;
	}
	io_ctx.handle->Read(records, sizeof(records), at);
	const string first(records, 48);
	const string second(records + XPT_RECORD, 48);
	const string third(records + 2 * XPT_RECORD, 8);
	const bool version_5 = first == "HEADER RECORD*******MEMBER  HEADER RECORD!!!!!!!" &&
	                       second == "HEADER RECORD*******DSCRPTR HEADER RECORD!!!!!!!";
	const bool version_8 = first == "HEADER RECORD*******MEMBV8  HEADER RECORD!!!!!!!" &&
	                       second == "HEADER RECORD*******DSCPTV8 HEADER RECORD!!!!!!!";
	return (version_5 || version_8) && third == "SAS     ";
}

//! An XPT file can hold several datasets, one after the other. ReadStat does not stop
//! after the rows of the first one: it returns the bytes of the next one as rows
//! (WizardMac/ReadStat#412). So a read ends where the second dataset starts. Returns
//! how many of the bytes in buf come before it.
static idx_t EndAtNextDataset(DuckDBIOContext &io_ctx, const char *buf, idx_t bytes) {
	static const string start = "HEADER RECORD*******MEMB";
	// The first dataset follows the library header, which is three records long.
	static constexpr idx_t FIRST_DATASET = 3 * XPT_RECORD;
	const idx_t begin = io_ctx.position;
	const idx_t end = begin + bytes;
	for (idx_t at = (begin + XPT_RECORD - 1) / XPT_RECORD * XPT_RECORD; at < end; at += XPT_RECORD) {
		// buf may hold only the first bytes of the header, so compare what is there.
		const auto len = MinValue<idx_t>(end - at, start.size());
		if (at <= FIRST_DATASET || start.compare(0, len, buf + (at - begin), len) != 0) {
			continue;
		}
		const bool found = IsXptDataset(io_ctx, at);
		io_ctx.handle->Seek(end); // the look ahead may have moved the file pointer
		if (found) {
			io_ctx.next_dataset = at;
			return at - begin;
		}
	}
	return bytes;
}

static ssize_t DuckDBReadHandler(void *buf, size_t nbyte, void *io_ctx_p) {
	auto &io_ctx = *static_cast<DuckDBIOContext *>(io_ctx_p);
	if (!io_ctx.handle) {
		return -1;
	}
	if (io_ctx.next_dataset != 0 && io_ctx.position >= io_ctx.next_dataset) {
		return 0;
	}
	try {
		auto bytes = static_cast<idx_t>(io_ctx.handle->Read(buf, nbyte));
		if (io_ctx.is_xpt) {
			bytes = EndAtNextDataset(io_ctx, static_cast<const char *>(buf), bytes);
		}
		io_ctx.position += bytes;
		io_ctx.ends_in_data = bytes < nbyte && HasNonBlank(static_cast<const char *>(buf), bytes);
		return static_cast<ssize_t>(bytes);
	} catch (...) {
		io_ctx.KeepException();
		return -1;
	}
}

static void InstallDuckDBIO(readstat_parser_t *parser, DuckDBIOContext &io_ctx) {
	readstat_set_open_handler(parser, DuckDBOpenHandler);
	readstat_set_close_handler(parser, DuckDBCloseHandler);
	readstat_set_seek_handler(parser, DuckDBSeekHandler);
	readstat_set_read_handler(parser, DuckDBReadHandler);
	readstat_set_io_ctx(parser, &io_ctx);
}

//! Parses the file and frees the parser. An exception of a read or a seek is
//! raised here, because ReadStat cannot be trusted to notice the -1: the
//! SAS7BDAT reader compares it with an unsigned length and goes on with the
//! bytes of the page before (#107).
static readstat_error_t ParseAndFree(readstat_parser_t *parser, DuckDBIOContext &io_ctx, const string &path,
                                     const string &format, void *ctx) {
	io_ctx.is_xpt = format == "xpt";
	auto error = ParseWithFormat(parser, path, format, ctx);
	readstat_set_io_ctx(parser, nullptr); // detach the caller's context before the free
	readstat_parser_free(parser);
	if (io_ctx.exception) {
		std::rethrow_exception(io_ctx.exception);
	}
	return error;
}

// ─── Errors ─────────────────────────────────────────────────────────────────────

//! ReadStat can report one error twice. The SAS7BDAT reader names the row and the
//! column of a bad string first, and then the page it is on.
static void KeepFirstMessage(string &kept, const char *message) {
	if (kept.empty() && message) {
		kept = message;
	}
}

//! The text for a failed parse. ReadStat's own message names the row and the
//! column, or the number of rows, so it is used when there is one. After a failed
//! open, read or seek it ends with strerror(errno) instead, and the handlers
//! above do not set errno.
static string ParseErrorText(readstat_error_t error, const string &message) {
	const bool io_error =
	    error == READSTAT_ERROR_OPEN || error == READSTAT_ERROR_READ || error == READSTAT_ERROR_SEEK;
	if (message.empty() || io_error) {
		return readstat_error_message(error);
	}
	// The SAS7BDAT reader quotes the bytes of a string that it cannot convert.
	return SanitizeUtf8(message.c_str(), message.size());
}

//! An XPT header holds no row count, and ReadStat accepts a file that ends inside
//! a row. An XPT file consists of 80-byte records, and blanks fill the last one.
//! So a complete file has only blanks after its last row, and its size is a
//! multiple of 80. A cut at the end of a row and of a record is not noticed: the
//! result is a valid shorter file. When the reader met a second dataset, only the
//! first one is checked.
static bool XptIsCutShort(const DuckDBIOContext &io_ctx) {
	const idx_t end = io_ctx.next_dataset != 0 ? io_ctx.next_dataset : io_ctx.file_size;
	return end % XPT_RECORD != 0 || io_ctx.ends_in_data;
}

// ─── Bind data ──────────────────────────────────────────────────────────────────

struct ReadStatBindData : public FunctionData {
	string path;
	string format;
	string encoding;
	// -1 when the format doesn't report a row count (e.g., XPT).
	int64_t row_count = 0;
	vector<string> column_names;
	vector<LogicalType> column_types;
	vector<string> column_formats;
	//! The date system of the file, from its format.
	StatDateSystem date_system = StatDateSystem::SAS;
	//! Keep the complete rows before a parse error instead of raising it.
	bool ignore_errors = false;
	string error_message;

	unique_ptr<FunctionData> Copy() const override {
		auto copy = make_uniq<ReadStatBindData>();
		copy->path = path;
		copy->format = format;
		copy->encoding = encoding;
		copy->date_system = date_system;
		copy->ignore_errors = ignore_errors;
		copy->row_count = row_count;
		copy->column_names = column_names;
		copy->column_types = column_types;
		copy->column_formats = column_formats;
		return std::move(copy);
	}

	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<ReadStatBindData>();
		return path == other.path && format == other.format && encoding == other.encoding &&
		       ignore_errors == other.ignore_errors;
	}
};

// ─── Bind-phase ReadStat callbacks ──────────────────────────────────────────────

static int BindMetadataHandler(readstat_metadata_t *metadata, void *ctx) {
	auto &bind_data = *static_cast<ReadStatBindData *>(ctx);
	// Some formats (notably XPT) report -1 for unknown row count.
	// We preserve the -1 so Execute can detect this and rely on
	// ReadStat's own EOF signal instead of a pre-known bound.
	bind_data.row_count = static_cast<int64_t>(readstat_get_row_count(metadata));
	return READSTAT_HANDLER_OK;
}

static int BindVariableHandler(int index, readstat_variable_t *variable, const char *val_labels, void *ctx) {
	auto &bind_data = *static_cast<ReadStatBindData *>(ctx);
	const char *name = readstat_variable_get_name(variable);
	readstat_type_t type = readstat_variable_get_type(variable);
	const char *format = readstat_variable_get_format(variable);

	bind_data.column_names.emplace_back(name ? name : "");
	bind_data.column_formats.emplace_back(format ? format : "");
	bind_data.column_types.push_back(MapReadStatType(type, format, bind_data.date_system));

	return READSTAT_HANDLER_OK;
}

static void BindErrorHandler(const char *error_message, void *ctx) {
	KeepFirstMessage(static_cast<ReadStatBindData *>(ctx)->error_message, error_message);
}

// The full schema is known from the header (every variable handler fires before
// any row data), so we abort as soon as the first value arrives — otherwise
// ReadStat streams and decodes the entire data section just to discard it, adding
// a full O(N) file read to every bind.
static int BindAbortValueHandler(int, readstat_variable_t *, readstat_value_t, void *) {
	return READSTAT_HANDLER_ABORT;
}

// ─── Bind function ──────────────────────────────────────────────────────────────

static unique_ptr<FunctionData> ReadStatBind(ClientContext &context, TableFunctionBindInput &input,
                                              vector<LogicalType> &return_types, compat::BindNames &names) {
	auto bind_data = make_uniq<ReadStatBindData>();
	bind_data->path = input.inputs[0].GetValue<string>();

	// Named parameters
	for (auto &kv : input.named_parameters) {
		if (kv.second.IsNull()) {
			continue;
		}
		if (kv.first == "format") {
			bind_data->format = StringUtil::Lower(kv.second.GetValue<string>());
		} else if (kv.first == "encoding") {
			bind_data->encoding = kv.second.GetValue<string>();
		} else if (kv.first == "ignore_errors") {
			bind_data->ignore_errors = kv.second.GetValue<bool>();
		}
	}

	// Auto-detect format if not specified
	if (bind_data->format.empty()) {
		bind_data->format = DetectFormat(bind_data->path);
	}
	if (bind_data->format.empty()) {
		throw InvalidInputException("Cannot detect file format. Specify it with: read_stat('file', format := 'sas7bdat')");
	}
	bind_data->date_system = DateSystemOfFile(bind_data->format);

	// Parse the header only: metadata + variables give us the schema, then
	// BindAbortValueHandler stops the parse before the data section is read.
	readstat_parser_t *parser = readstat_parser_init();
	readstat_set_metadata_handler(parser, BindMetadataHandler);
	readstat_set_variable_handler(parser, BindVariableHandler);
	readstat_set_value_handler(parser, BindAbortValueHandler);
	readstat_set_error_handler(parser, BindErrorHandler);

	DuckDBIOContext io_ctx;
	io_ctx.fs = &FileSystem::GetFileSystem(context);
	InstallDuckDBIO(parser, io_ctx);

	if (!bind_data->encoding.empty()) {
		readstat_set_file_character_encoding(parser, bind_data->encoding.c_str());
	}

	auto error = ParseAndFree(parser, io_ctx, bind_data->path, bind_data->format, bind_data.get());

	// READSTAT_ERROR_USER_ABORT is expected: it's how BindAbortValueHandler stops
	// after the header. An empty file finishes with READSTAT_OK (no value seen).
	if (error != READSTAT_OK && error != READSTAT_ERROR_USER_ABORT) {
		throw IOException("Failed to read '%s': %s", bind_data->path, ParseErrorText(error, bind_data->error_message));
	}

	// Set result schema
	for (idx_t i = 0; i < bind_data->column_names.size(); i++) {
		names.push_back(compat::Ident(bind_data->column_names[i]));
		return_types.push_back(bind_data->column_types[i]);
	}

	return std::move(bind_data);
}

// ─── Global state ───────────────────────────────────────────────────────────────

// Option A (parse-once). The previous design re-invoked the ReadStat parser for
// every 2048-row output chunk with an increasing row_offset, which is O(N^2):
// ReadStat's row_offset reads and decodes every skipped row instead of seeking,
// and each chunk re-opened and re-read the file from byte 0. Now the file is
// parsed a single time at InitGlobal into a (spillable) ColumnDataCollection, and
// Execute streams chunks out of it.
// See notes/engineering/2026-06-xpt-reader-quadratic.md.
struct ReadStatGlobalState : public GlobalTableFunctionState {
	unique_ptr<ColumnDataCollection> buffer;
	ColumnDataScanState scan_state;
	bool scan_initialized = false;
};

// ─── Load-phase ReadStat callbacks ───────────────────────────────────────────────
// ReadStat hands values in row-major order (every variable of row r, then row
// r+1). We stage rows into a DataChunk and append it to the buffer whenever it
// fills. A row counts once its last cell is written. When the parse stops inside
// a row, that row is dropped: its other cells hold whatever the chunk held before.

struct ReadStatLoadContext {
	const ReadStatBindData *bind_data;
	ColumnDataCollection *buffer;
	ColumnDataAppendState *append_state;
	DataChunk *staging;
	idx_t columns = 0; // columns that the load parse has announced
	idx_t flushed = 0; // complete rows already appended to the buffer
	idx_t staged = 0;  // complete rows held in the staging chunk
	idx_t cells = 0;   // cells written into the row after the staged ones
	string error_message;
	//! The exception that stopped the parse, see RunInCallback.
	std::exception_ptr exception;
};

//! Runs fn inside a ReadStat callback. An exception must not pass through
//! ReadStat's C frames, so it is kept and the parse is stopped.
template <class FN>
static int RunInCallback(ReadStatLoadContext &lc, FN fn) {
	try {
		fn();
		return READSTAT_HANDLER_OK;
	} catch (...) {
		lc.exception = std::current_exception();
		return READSTAT_HANDLER_ABORT;
	}
}

//! Appends the complete rows of the staging chunk to the buffer.
static void FlushStaging(ReadStatLoadContext &lc) {
	if (lc.staged == 0) {
		return;
	}
	compat::SetCardinality(*lc.staging, lc.staged);
	lc.buffer->Append(*lc.append_state, *lc.staging);
	lc.staging->Reset();
	lc.flushed += lc.staged;
	lc.staged = 0;
}

static void ThrowColumnsChanged(const ReadStatBindData &bind_data) {
	throw IOException("Failed to read '%s': the columns of the file changed after the query was prepared",
	                  bind_data.path);
}

//! A prepared query keeps its bind data, and the file can change before the query
//! runs. Every column has to be the one that the bind parse saw at this position.
static void CheckColumn(ReadStatLoadContext &lc, readstat_variable_t *variable) {
	auto &bind_data = *lc.bind_data;
	const char *name = readstat_variable_get_name(variable);
	const char *format = readstat_variable_get_format(variable);
	const idx_t col = lc.columns++;
	if (col >= bind_data.column_names.size() || bind_data.column_names[col] != (name ? name : "") ||
	    bind_data.column_formats[col] != (format ? format : "") ||
	    bind_data.column_types[col] !=
	        MapReadStatType(readstat_variable_get_type(variable), format, bind_data.date_system)) {
		ThrowColumnsChanged(bind_data);
	}
}

static void LoadValue(ReadStatLoadContext &lc, readstat_variable_t *variable, readstat_value_t value) {
	if (lc.columns != lc.bind_data->column_types.size()) {
		ThrowColumnsChanged(*lc.bind_data);
	}
	const idx_t row = lc.staged;
	const int col = readstat_variable_get_index(variable);
	auto &vec = lc.staging->data[col];

	if (readstat_value_is_system_missing(value) || readstat_value_is_tagged_missing(value) ||
	    readstat_value_is_defined_missing(value, variable)) {
		FlatVector::SetNull(vec, row, true);
	} else {
		WriteReadStatValue(value, variable, lc.bind_data->column_types[col], lc.bind_data->date_system, vec, row);
	}
	if (++lc.cells < lc.columns) {
		return;
	}
	lc.cells = 0;
	if (++lc.staged == STANDARD_VECTOR_SIZE) {
		FlushStaging(lc);
	}
}

static int LoadValueHandler(int, readstat_variable_t *variable, readstat_value_t value, void *ctx) {
	auto &lc = *static_cast<ReadStatLoadContext *>(ctx);
	return RunInCallback(lc, [&]() { LoadValue(lc, variable, value); });
}

static int LoadNoopMetadataHandler(readstat_metadata_t *, void *) {
	return READSTAT_HANDLER_OK;
}

static int LoadVariableHandler(int, readstat_variable_t *variable, const char *, void *ctx) {
	auto &lc = *static_cast<ReadStatLoadContext *>(ctx);
	return RunInCallback(lc, [&]() { CheckColumn(lc, variable); });
}

static void LoadErrorHandler(const char *error_message, void *ctx) {
	KeepFirstMessage(static_cast<ReadStatLoadContext *>(ctx)->error_message, error_message);
}

// ─── InitGlobal: parse the whole file into the buffer ────────────────────────────

static unique_ptr<GlobalTableFunctionState> ReadStatInitGlobal(ClientContext &context,
                                                                TableFunctionInitInput &input) {
	auto &bind_data = input.bind_data->Cast<ReadStatBindData>();
	auto state = make_uniq<ReadStatGlobalState>();
	state->buffer = make_uniq<ColumnDataCollection>(context, bind_data.column_types);

	ColumnDataAppendState append_state;
	state->buffer->InitializeAppend(append_state);
	DataChunk staging;
	state->buffer->InitializeScanChunk(staging);

	ReadStatLoadContext lc;
	lc.bind_data = &bind_data;
	lc.buffer = state->buffer.get();
	lc.append_state = &append_state;
	lc.staging = &staging;

	readstat_parser_t *parser = readstat_parser_init();
	readstat_set_metadata_handler(parser, LoadNoopMetadataHandler);
	readstat_set_variable_handler(parser, LoadVariableHandler);
	readstat_set_value_handler(parser, LoadValueHandler);
	readstat_set_error_handler(parser, LoadErrorHandler);

	DuckDBIOContext io_ctx;
	io_ctx.fs = &FileSystem::GetFileSystem(context);
	InstallDuckDBIO(parser, io_ctx);

	if (!bind_data.encoding.empty()) {
		readstat_set_file_character_encoding(parser, bind_data.encoding.c_str());
	}

	// An exception is not a parse error (out of memory, a lost connection, a file
	// that changed), so ignore_errors does not apply to it.
	auto error = ParseAndFree(parser, io_ctx, bind_data.path, bind_data.format, &lc);
	if (lc.exception) {
		std::rethrow_exception(lc.exception);
	}

	// Append the final partial chunk.
	FlushStaging(lc);

	string problem;
	if (error != READSTAT_OK) {
		problem = ParseErrorText(error, lc.error_message);
	} else if (bind_data.format == "xpt" && XptIsCutShort(io_ctx)) {
		problem = "the file is cut short";
	}
	if (problem.empty()) {
		return std::move(state);
	}
	if (lc.flushed == 0) {
		throw IOException("Failed to read '%s': %s", bind_data.path, problem);
	}
	if (!bind_data.ignore_errors) {
		string rows = to_string(lc.flushed);
		if (bind_data.row_count >= 0) {
			rows += " of " + to_string(bind_data.row_count);
		}
		throw IOException(
		    "Failed to read '%s' after %s rows: %s. Set ignore_errors := true to keep the rows before the error.",
		    bind_data.path, rows, problem);
	}
	return std::move(state);
}

// ─── Execute: stream chunks from the buffer ──────────────────────────────────────

static void ReadStatExecute(ClientContext &, TableFunctionInput &input, DataChunk &output) {
	auto &state = input.global_state->Cast<ReadStatGlobalState>();
	if (!state.scan_initialized) {
		state.buffer->InitializeScan(state.scan_state);
		state.scan_initialized = true;
	}
	state.buffer->Scan(state.scan_state, output);
}

// ─── Replacement scan ───────────────────────────────────────────────────────────

static unique_ptr<TableRef> ReadStatReplacementScan(ClientContext &context, ReplacementScanInput &input,
                                                     optional_ptr<ReplacementScanData> data) {
	auto table_name = ReplacementScan::GetFullPath(input);
	auto format = DetectFormat(table_name);
	if (format.empty()) {
		return nullptr;
	}

	auto table_function = make_uniq<TableFunctionRef>();
	vector<unique_ptr<ParsedExpression>> children;
	children.push_back(compat::ConstantString(table_name));
	table_function->function = make_uniq<FunctionExpression>("read_stat", std::move(children));
	return std::move(table_function);
}

// ─── read_stat_metadata: introspection table function ─────────────────────────
// Returns one row per variable in the file with name / type / format / label,
// without actually scanning the data. Useful for inspecting unfamiliar SAS /
// SPSS / Stata files before importing, and for verifying that column comments
// flowed through to ReadStat's variable labels on COPY ... TO 'file.{xpt,sas7bdat,sav,por}'.
//
// All four metadata fields come from the same readstat_metadata_handler /
// readstat_variable_handler callbacks the reader already uses; we just collect
// them into rows instead of populating a schema. ReadStat's row handler is
// disabled via row_limit=0 — only header records are parsed.

struct ReadStatMetadataRow {
	string column_name;
	string type;
	string format;
	string label;
};

struct ReadStatMetadataBindData : public FunctionData {
	string path;
	string format_name;
	string encoding;
	vector<ReadStatMetadataRow> rows;
	string error_message;

	unique_ptr<FunctionData> Copy() const override {
		auto c = make_uniq<ReadStatMetadataBindData>();
		c->path = path;
		c->format_name = format_name;
		c->encoding = encoding;
		c->rows = rows;
		return std::move(c);
	}
	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<ReadStatMetadataBindData>();
		return path == other.path && format_name == other.format_name;
	}
};

static const char *ReadStatTypeName(readstat_type_t t) {
	switch (t) {
	case READSTAT_TYPE_STRING:
		return "STRING";
	case READSTAT_TYPE_STRING_REF:
		return "STRING_REF";
	case READSTAT_TYPE_INT8:
		return "INT8";
	case READSTAT_TYPE_INT16:
		return "INT16";
	case READSTAT_TYPE_INT32:
		return "INT32";
	case READSTAT_TYPE_FLOAT:
		return "FLOAT";
	case READSTAT_TYPE_DOUBLE:
		return "DOUBLE";
	}
	return "UNKNOWN";
}

static int MetadataVariableHandler(int index, readstat_variable_t *variable, const char *val_labels, void *ctx) {
	auto &bind_data = *static_cast<ReadStatMetadataBindData *>(ctx);
	const char *name = readstat_variable_get_name(variable);
	const char *format = readstat_variable_get_format(variable);
	const char *label = readstat_variable_get_label(variable);
	auto type = readstat_variable_get_type(variable);

	ReadStatMetadataRow row;
	row.column_name = name ? name : "";
	row.type = ReadStatTypeName(type);
	row.format = format ? format : "";
	row.label = label ? label : "";
	bind_data.rows.push_back(std::move(row));
	return READSTAT_HANDLER_OK;
}

static void MetadataErrorHandler(const char *error_message, void *ctx) {
	KeepFirstMessage(static_cast<ReadStatMetadataBindData *>(ctx)->error_message, error_message);
}

static unique_ptr<FunctionData> ReadStatMetadataBind(ClientContext &context, TableFunctionBindInput &input,
                                                     vector<LogicalType> &return_types, compat::BindNames &names) {
	auto bind_data = make_uniq<ReadStatMetadataBindData>();
	bind_data->path = input.inputs[0].GetValue<string>();

	for (auto &kv : input.named_parameters) {
		if (kv.second.IsNull()) {
			continue;
		}
		if (kv.first == "format") {
			bind_data->format_name = StringUtil::Lower(kv.second.GetValue<string>());
		} else if (kv.first == "encoding") {
			bind_data->encoding = kv.second.GetValue<string>();
		}
	}

	if (bind_data->format_name.empty()) {
		bind_data->format_name = DetectFormat(bind_data->path);
	}
	if (bind_data->format_name.empty()) {
		throw InvalidInputException(
		    "Cannot detect file format. Specify with: read_stat_metadata('file', format := 'sas7bdat')");
	}

	readstat_parser_t *parser = readstat_parser_init();
	readstat_set_variable_handler(parser, MetadataVariableHandler);
	readstat_set_error_handler(parser, MetadataErrorHandler);
	readstat_set_row_limit(parser, 0);

	DuckDBIOContext io_ctx;
	io_ctx.fs = &FileSystem::GetFileSystem(context);
	InstallDuckDBIO(parser, io_ctx);

	if (!bind_data->encoding.empty()) {
		readstat_set_file_character_encoding(parser, bind_data->encoding.c_str());
	}

	auto error = ParseAndFree(parser, io_ctx, bind_data->path, bind_data->format_name, bind_data.get());

	if (error != READSTAT_OK) {
		throw IOException("Failed to read metadata from '%s': %s", bind_data->path,
		                  ParseErrorText(error, bind_data->error_message));
	}

	names = {"column_name", "type", "format", "label"};
	return_types = {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR};
	return std::move(bind_data);
}

struct ReadStatMetadataGlobalState : public GlobalTableFunctionState {
	idx_t offset = 0;
};

static unique_ptr<GlobalTableFunctionState> ReadStatMetadataInitGlobal(ClientContext &, TableFunctionInitInput &) {
	return make_uniq<ReadStatMetadataGlobalState>();
}

static void ReadStatMetadataExecute(ClientContext &, TableFunctionInput &input, DataChunk &output) {
	auto &bind_data = input.bind_data->Cast<ReadStatMetadataBindData>();
	auto &state = input.global_state->Cast<ReadStatMetadataGlobalState>();

	idx_t available = bind_data.rows.size() - state.offset;
	idx_t emit = std::min<idx_t>(available, STANDARD_VECTOR_SIZE);
	for (idx_t i = 0; i < emit; i++) {
		auto &row = bind_data.rows[state.offset + i];
		output.data[0].SetValue(i, Value(row.column_name));
		output.data[1].SetValue(i, Value(row.type));
		output.data[2].SetValue(i, Value(row.format));
		output.data[3].SetValue(i, Value(row.label));
	}
	compat::SetCardinality(output, emit);
	state.offset += emit;
}

// ─── Registration ───────────────────────────────────────────────────────────────

void RegisterReadStat(ExtensionLoader &loader) {
	TableFunction func("read_stat", {LogicalType::VARCHAR}, ReadStatExecute, ReadStatBind, ReadStatInitGlobal);
	compat::AddNamedParameter(func, "format", LogicalType::VARCHAR);
	compat::AddNamedParameter(func, "encoding", LogicalType::VARCHAR);
	compat::AddNamedParameter(func, "ignore_errors", LogicalType::BOOLEAN);
	statsduck::RegisterDocumented(loader, std::move(func),
	                              "Read SAS (.sas7bdat/.xpt), SPSS (.sav/.por), or Stata (.dta) files as "
	                              "a table. A file that cannot be read to its end is an error; with "
	                              "ignore_errors the complete rows before the error are returned.",
	                              {"path", "format", "encoding", "ignore_errors"},
	                              "SELECT * FROM read_stat('data.sav')");

	TableFunction meta("read_stat_metadata", {LogicalType::VARCHAR}, ReadStatMetadataExecute, ReadStatMetadataBind,
	                   ReadStatMetadataInitGlobal);
	compat::AddNamedParameter(meta, "format", LogicalType::VARCHAR);
	compat::AddNamedParameter(meta, "encoding", LogicalType::VARCHAR);
	statsduck::RegisterDocumented(loader, std::move(meta),
	                              "Variable-level metadata (labels, formats, value labels) of a "
	                              "SAS/SPSS/Stata file.",
	                              {"path", "format", "encoding"},
	                              "SELECT * FROM read_stat_metadata('data.sav')");

	auto &db = loader.GetDatabaseInstance();
	auto &config = DBConfig::GetConfig(db);
	config.replacement_scans.emplace_back(ReadStatReplacementScan);
}

} // namespace duckdb
