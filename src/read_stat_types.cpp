#include "read_stat_types.hpp"
#include "portable_string_hash.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/time.hpp"
#include "duckdb_compat.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_set>

namespace duckdb {

namespace compat = statsduck::compat;

// std::string-keyed set with an in-extension hash — the default
// std::hash<std::string> lowers to libc++ std::__hash_memory, which
// duckdb-wasm's main module doesn't export (→ stubbed → WASM crash on lookup).
// See portable_string_hash.hpp.
using StrSet = std::unordered_set<string, stats_duck::PortableStringHash>;

// ─── Format names ───────────────────────────────────────────────────────────────
// Names without width and decimals, see FormatName. SAS and SPSS share some names,
// so each has its own lists.

static const StrSet SAS_DATE_FORMATS = {
    "DATE",     "DDMMYY",   "DDMMYYB",  "DDMMYYC",  "DDMMYYD", "DDMMYYN", "DDMMYYP", "DDMMYYS",
    "MMDDYY",   "MMDDYYB",  "MMDDYYC",  "MMDDYYD",  "MMDDYYN", "MMDDYYP", "MMDDYYS", "YYMMDD",
    "YYMMDDB",  "YYMMDDC",  "YYMMDDD",  "YYMMDDN",  "YYMMDDP", "YYMMDDS", "JULDAY",  "JULIAN",
    "WEEKDATE", "WEEKDATX", "WORDDATE", "WORDDATX", "MONYY",   "YYQ",     "B8601DA", "E8601DA",
    "IS8601DA",
};

static const StrSet SAS_DATETIME_FORMATS = {
    "DATETIME", "DATEAMPM", "MDYAMPM", "B8601DT", "E8601DT", "IS8601DT",
    // These two show the date of a datetime. The number is still a datetime.
    "DTDATE", "B8601DN",
};

static const StrSet SAS_TIME_FORMATS = {
    "TIME", "TIMEAMPM", "TOD", "HHMM", "HHMMSS", "B8601TM", "E8601TM", "IS8601TM",
};

static const StrSet SPSS_DATE_FORMATS = {"DATE", "ADATE", "EDATE", "JDATE", "SDATE"};

static const StrSet SPSS_DATETIME_FORMATS = {"DATETIME", "YMDHMS"};

// DTIME is not here. It shows days and hours, and a TIME cannot hold the days.
static const StrSet SPSS_TIME_FORMATS = {"TIME"};

enum class TemporalKind { NONE, DATE, TIMESTAMP, TIME };

//! The name of a SAS or SPSS format in upper case, without width and decimals:
//! "MMDDYY10." is MMDDYY, "E8601DT26.6" is E8601DT. A name never ends in a digit.
static string FormatName(const string &format) {
	auto end = std::min(format.find('.'), format.size());
	while (end > 0 && StringUtil::CharacterIsDigit(format[end - 1])) {
		end--;
	}
	return StringUtil::Upper(format.substr(0, end));
}

static TemporalKind ClassifyStataFormat(const string &fmt) {
	// Check TIME before TIMESTAMP since both use %tc
	if (fmt.rfind("%td", 0) == 0 || fmt.rfind("%d", 0) == 0) {
		return TemporalKind::DATE;
	}
	// Stata time-only: %tc with only HH/MM/SS components (no date parts)
	if (fmt.find("HH") != string::npos && fmt.find("DD") == string::npos && fmt.find("CC") == string::npos &&
	    fmt.find("YY") == string::npos && fmt.find("NN") == string::npos) {
		if (fmt.rfind("%tc", 0) == 0 || fmt.rfind("%tC", 0) == 0) {
			return TemporalKind::TIME;
		}
	}
	if (fmt.rfind("%tC", 0) == 0 || fmt.rfind("%tc", 0) == 0) {
		return TemporalKind::TIMESTAMP;
	}
	return TemporalKind::NONE;
}

//! Determine if a format string represents a temporal type.
static TemporalKind ClassifyFormat(const char *format, StatDateSystem date_system) {
	if (!format || format[0] == '\0') {
		return TemporalKind::NONE;
	}
	if (date_system == StatDateSystem::STATA) {
		return ClassifyStataFormat(format);
	}
	const bool spss = date_system == StatDateSystem::SPSS;
	const auto name = FormatName(format);
	if ((spss ? SPSS_DATETIME_FORMATS : SAS_DATETIME_FORMATS).count(name)) {
		return TemporalKind::TIMESTAMP;
	}
	if ((spss ? SPSS_DATE_FORMATS : SAS_DATE_FORMATS).count(name)) {
		return TemporalKind::DATE;
	}
	if ((spss ? SPSS_TIME_FORMATS : SAS_TIME_FORMATS).count(name)) {
		return TemporalKind::TIME;
	}
	return TemporalKind::NONE;
}

// ─── Type mapping ───────────────────────────────────────────────────────────────

StatDateSystem DateSystemOfFile(const string &file_format) {
	if (file_format == "dta") {
		return StatDateSystem::STATA;
	}
	if (file_format == "sav" || file_format == "zsav" || file_format == "por") {
		return StatDateSystem::SPSS;
	}
	return StatDateSystem::SAS;
}

LogicalType MapReadStatType(readstat_type_t type, const char *format, StatDateSystem date_system) {
	switch (type) {
	case READSTAT_TYPE_STRING:
	case READSTAT_TYPE_STRING_REF:
		return LogicalType::VARCHAR;
	case READSTAT_TYPE_INT8:
		return LogicalType::TINYINT;
	case READSTAT_TYPE_INT16:
		return LogicalType::SMALLINT;
	case READSTAT_TYPE_INT32:
		return LogicalType::INTEGER;
	case READSTAT_TYPE_FLOAT:
		return LogicalType::FLOAT;
	case READSTAT_TYPE_DOUBLE: {
		auto kind = ClassifyFormat(format, date_system);
		switch (kind) {
		case TemporalKind::DATE:
			return LogicalType::DATE;
		case TemporalKind::TIMESTAMP:
			return LogicalType::TIMESTAMP;
		case TemporalKind::TIME:
			return LogicalType::TIME;
		default:
			return LogicalType::DOUBLE;
		}
	}
	default:
		return LogicalType::VARCHAR;
	}
}

// ─── Value conversion helpers ───────────────────────────────────────────────────

static void WriteDateValue(double raw, StatDateSystem date_system, Vector &vec, idx_t row) {
	int32_t days;
	switch (date_system) {
	case StatDateSystem::SPSS:
		// SPSS: raw is seconds since 1582-10-14
		days = static_cast<int32_t>(raw / 86400.0) + SPSS_EPOCH_OFFSET;
		break;
	case StatDateSystem::STATA:
		// Stata: raw is days since 1960-01-01
		days = static_cast<int32_t>(raw) + STATA_EPOCH_OFFSET;
		break;
	case StatDateSystem::SAS:
	default:
		// SAS: raw is days since 1960-01-01, in the calendar of SAS
		days = static_cast<int32_t>(raw) + SasSkippedLeapDays(raw, 1) + SAS_EPOCH_OFFSET;
		break;
	}
	compat::WriteData<int32_t>(vec)[row] = days;
}

static void WriteTimestampValue(double raw, StatDateSystem date_system, Vector &vec, idx_t row) {
	double seconds;
	int32_t epoch_offset;

	switch (date_system) {
	case StatDateSystem::SPSS:
		// SPSS: raw is seconds since 1582-10-14
		seconds = raw;
		epoch_offset = SPSS_EPOCH_OFFSET;
		break;
	case StatDateSystem::STATA:
		// Stata %tc/%tC: raw is milliseconds since 1960-01-01
		seconds = raw / 1000.0;
		epoch_offset = STATA_EPOCH_OFFSET;
		break;
	case StatDateSystem::SAS:
	default:
		// SAS: raw is seconds since 1960-01-01, in the calendar of SAS
		seconds = raw + 86400.0 * SasSkippedLeapDays(raw, 86400.0);
		epoch_offset = SAS_EPOCH_OFFSET;
		break;
	}

	auto total_days = static_cast<int64_t>(seconds / 86400.0);
	double remaining_secs = seconds - static_cast<double>(total_days) * 86400.0;
	int64_t micros =
	    (total_days + epoch_offset) * 86400LL * 1000000LL + static_cast<int64_t>(remaining_secs * 1000000.0);
	compat::WriteData<int64_t>(vec)[row] = micros;
}

static void WriteTimeValue(double raw, StatDateSystem date_system, Vector &vec, idx_t row) {
	double secs;
	if (date_system == StatDateSystem::STATA) {
		// Stata: raw is milliseconds since 1960-01-01, extract time-of-day
		secs = std::fmod(raw / 1000.0, 86400.0);
	} else {
		// SAS/SPSS: raw is seconds since midnight
		secs = std::fmod(raw, 86400.0);
	}
	if (secs < 0.0) {
		secs += 86400.0;
	}
	compat::WriteData<int64_t>(vec)[row] = static_cast<int64_t>(secs * 1000000.0);
}

// ─── UTF-8 sanitization ────────────────────────────────────────────────────────
// ReadStat is supposed to convert strings to UTF-8 via iconv, but this fails
// silently for some formats/encodings (e.g., XPT files with Windows-1252
// characters). DuckDB's string heap asserts valid UTF-8, so we must ensure
// every string we hand over is clean. Invalid bytes are replaced with U+FFFD.

std::string SanitizeUtf8(const char *data, size_t len) {
	std::string result;
	result.reserve(len);
	size_t i = 0;
	while (i < len) {
		auto byte = static_cast<unsigned char>(data[i]);
		if (byte < 0x80) {
			// ASCII — always valid.
			result.push_back(static_cast<char>(byte));
			i++;
		} else if ((byte & 0xE0) == 0xC0) {
			// 2-byte sequence: 110xxxxx 10xxxxxx
			if (i + 1 < len && (static_cast<unsigned char>(data[i + 1]) & 0xC0) == 0x80) {
				result.push_back(data[i]);
				result.push_back(data[i + 1]);
				i += 2;
			} else {
				result.append("\xEF\xBF\xBD"); // U+FFFD
				i++;
			}
		} else if ((byte & 0xF0) == 0xE0) {
			// 3-byte sequence: 1110xxxx 10xxxxxx 10xxxxxx
			if (i + 2 < len && (static_cast<unsigned char>(data[i + 1]) & 0xC0) == 0x80 &&
			    (static_cast<unsigned char>(data[i + 2]) & 0xC0) == 0x80) {
				result.push_back(data[i]);
				result.push_back(data[i + 1]);
				result.push_back(data[i + 2]);
				i += 3;
			} else {
				result.append("\xEF\xBF\xBD");
				i++;
			}
		} else if ((byte & 0xF8) == 0xF0) {
			// 4-byte sequence: 11110xxx 10xxxxxx 10xxxxxx 10xxxxxx
			if (i + 3 < len && (static_cast<unsigned char>(data[i + 1]) & 0xC0) == 0x80 &&
			    (static_cast<unsigned char>(data[i + 2]) & 0xC0) == 0x80 &&
			    (static_cast<unsigned char>(data[i + 3]) & 0xC0) == 0x80) {
				result.push_back(data[i]);
				result.push_back(data[i + 1]);
				result.push_back(data[i + 2]);
				result.push_back(data[i + 3]);
				i += 4;
			} else {
				result.append("\xEF\xBF\xBD");
				i++;
			}
		} else {
			// Invalid leading byte (0x80-0xBF, 0xF8-0xFF, lone continuation byte).
			result.append("\xEF\xBF\xBD");
			i++;
		}
	}
	return result;
}

// ─── Public API ─────────────────────────────────────────────────────────────────

void WriteReadStatValue(readstat_value_t value, readstat_variable_t *variable, const LogicalType &target_type,
                        StatDateSystem date_system, Vector &vec, idx_t row) {
	auto type_id = target_type.id();

	switch (type_id) {
	case LogicalTypeId::VARCHAR: {
		const char *str = readstat_string_value(value);
		if (str) {
			size_t len = strlen(str);
			auto clean = SanitizeUtf8(str, len);
			compat::WriteData<string_t>(vec)[row] = StringVector::AddString(vec, clean);
		} else {
			FlatVector::SetNull(vec, row, true);
		}
		break;
	}
	case LogicalTypeId::TINYINT:
		compat::WriteData<int8_t>(vec)[row] = readstat_int8_value(value);
		break;
	case LogicalTypeId::SMALLINT:
		compat::WriteData<int16_t>(vec)[row] = readstat_int16_value(value);
		break;
	case LogicalTypeId::INTEGER:
		compat::WriteData<int32_t>(vec)[row] = readstat_int32_value(value);
		break;
	case LogicalTypeId::FLOAT:
		compat::WriteData<float>(vec)[row] = readstat_float_value(value);
		break;
	case LogicalTypeId::DOUBLE:
		compat::WriteData<double>(vec)[row] = readstat_double_value(value);
		break;
	case LogicalTypeId::DATE:
		WriteDateValue(readstat_double_value(value), date_system, vec, row);
		break;
	case LogicalTypeId::TIMESTAMP:
		WriteTimestampValue(readstat_double_value(value), date_system, vec, row);
		break;
	case LogicalTypeId::TIME:
		WriteTimeValue(readstat_double_value(value), date_system, vec, row);
		break;
	default:
		FlatVector::SetNull(vec, row, true);
		break;
	}
}

} // namespace duckdb
