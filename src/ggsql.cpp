#include "ggsql.hpp"

#include "ggsql_grammar.hpp"
#include "ggsql_marks_internal.hpp"

#include "duckdb/common/error_data.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb_compat.hpp"
#include "duckdb/common/insertion_order_preserving_map.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/parser_extension.hpp"
#include "duckdb/planner/binder.hpp"

// DuckDB v1.5.x moved parser-extension registration from
// DBConfig::parser_extensions to the ExtensionCallbackManager. Feature-detect
// the header so this one source compiles against both: v1.4.3 (the pinned /
// duckdb-wasm-bundle target) and v1.5.1+ (native). See RegisterGgsql below.
#if __has_include("duckdb/main/extension_callback_manager.hpp")
#include "duckdb/main/extension_callback_manager.hpp"
#define STATSDUCK_DUCKDB_HAS_CALLBACK_MANAGER 1
#endif

#include <algorithm>

namespace duckdb {

namespace compat = statsduck::compat;
namespace ggsql {

namespace {

string BuildProjectedSql(const VisualizeStatement &stmt) {
	string sql;
	// Prepend any leading WITH clause so the FROM and aesthetic expressions
	// can resolve CTE-bound names. CTEs are scoped to the inner query when a
	// mark wraps the projection (e.g. `SELECT * FROM (<projected>) ORDER BY x`),
	// so passing the WITH through verbatim works with line / bar /
	// area / errorband / regression wraps without extra handling.
	if (!stmt.with_clause.empty()) {
		sql += stmt.with_clause + " ";
	}
	sql += "SELECT ";
	for (size_t i = 0; i < stmt.aesthetics.size(); i++) {
		if (i > 0) {
			sql += ", ";
		}
		sql += stmt.aesthetics[i].expression + " AS " + stmt.aesthetics[i].aesthetic;
	}
	sql += " FROM " + stmt.from_table;
	return sql;
}

bool HasAesthetic(const VisualizeStatement &stmt, const string &name) {
	for (const auto &a : stmt.aesthetics) {
		if (StringUtil::CIEquals(a.aesthetic, name)) {
			return true;
		}
	}
	return false;
}

struct CompiledResult {
	string spec_json;
	vector<pair<string, string>> layer_sqls;
};

// Apply the layer's STAT modifier to a freshly-rendered MarkResult.
//   identity / "" : no-op
//   smooth        : prepend a Vega-Lite loess transform on (x, y), grouped by
//                   color if mapped. Rejected if the mark already emitted its
//                   own `"transform":` block (regression / density / violin /
//                   histogram), since two transform keys would be ambiguous.
//   summary       : rewrite data_sql to `SELECT x [, color, facet, facet2],
//                   AVG(y) AS y FROM (projected) GROUP BY ... ORDER BY x`.
void ApplyStat(MarkResult &rendered, const VisualizeStatement &stmt, const DrawLayer &layer,
               const string &projected_sql) {
	if (layer.stat.empty() || layer.stat == "identity") {
		return;
	}
	if (layer.stat == "smooth") {
		if (rendered.layer_body.compare(0, 12, "\"transform\":") == 0) {
			throw InvalidInputException(
			    "visualize: STAT smooth is not allowed on '%s' (mark already emits a transform)",
			    layer.mark);
		}
		string loess = "\"transform\":[{\"loess\":\"y\",\"on\":\"x\"";
		if (HasAesthetic(stmt, "color")) {
			loess += ",\"groupby\":[\"color\"]";
		}
		loess += "}],";
		rendered.layer_body = loess + rendered.layer_body;
		return;
	}
	if (layer.stat == "summary") {
		string group_by = "x";
		if (HasAesthetic(stmt, "color")) {
			group_by += ", color";
		}
		if (HasAesthetic(stmt, "facet")) {
			group_by += ", facet";
		}
		if (HasAesthetic(stmt, "facet2")) {
			group_by += ", facet2";
		}
		rendered.data_sql = "SELECT " + group_by + ", AVG(y) AS y FROM (" + projected_sql +
		                    ") GROUP BY " + group_by + " ORDER BY x";
		return;
	}
}

MarkResult RenderLayer(ClientContext &context, const VisualizeStatement &stmt,
                       const DrawLayer &layer, const string &projected_sql) {
	const auto &info = LookupMark(context, layer.mark);
	for (const auto &req : info.required_aesthetics) {
		if (!HasAesthetic(stmt, req)) {
			throw InvalidInputException("visualize: '%s' requires '%s' aesthetic", layer.mark, req);
		}
	}
	MarkContext ctx{stmt.aesthetics, projected_sql};
	MarkResult rendered = info.render(ctx);
	ApplyStat(rendered, stmt, layer, projected_sql);
	return rendered;
}

bool HasFacet(const VisualizeStatement &stmt) {
	for (const auto &a : stmt.aesthetics) {
		if (StringUtil::CIEquals(a.aesthetic, "facet")) {
			return true;
		}
	}
	return false;
}

bool Has2DFacet(const VisualizeStatement &stmt) {
	for (const auto &a : stmt.aesthetics) {
		if (StringUtil::CIEquals(a.aesthetic, "facet2")) {
			return true;
		}
	}
	return false;
}

// A mark may show an aesthetic as a facet channel of its own instead of as the
// channel of that name. The violin does: its x is a `column` facet, and its
// "x" channel is the density axis, which it hides. Returns the position of the
// opening brace of that facet channel in the layer body, or npos.
size_t FindFacetChannel(const string &layer_body, const string &aesthetic) {
	static const char *const kFacetChannels[] = {"column", "row", "facet"};
	for (const char *facet_channel : kFacetChannels) {
		string needle = string("\"") + facet_channel + "\":{\"field\":\"" + aesthetic + "\"";
		size_t pos = layer_body.find(needle);
		if (pos != string::npos) {
			return layer_body.find('{', pos);
		}
	}
	return string::npos;
}

// The default title of a header: the source expression of the aesthetic, as
// the statement has it (#48). Vega-Lite would take the field name, which is
// the alias of the layer SQL ("x", "facet"). An expression that is one quoted
// identifier is written without its quotes.
string SourceTitle(const VisualizeStatement &stmt, const string &aesthetic) {
	for (const auto &a : stmt.aesthetics) {
		if (!StringUtil::CIEquals(a.aesthetic, aesthetic)) {
			continue;
		}
		const string &expr = a.expression;
		if (expr.size() < 2 || expr.front() != '"' || expr.back() != '"') {
			return expr;
		}
		string name;
		for (size_t i = 1; i + 1 < expr.size(); i++) {
			if (expr[i] == '"') {
				if (i + 2 < expr.size() && expr[i + 1] == '"') {
					i++; // "" inside a quoted identifier is one quote
				} else {
					return expr; // the quote ends the identifier: more text follows
				}
			}
			name += expr[i];
		}
		return name;
	}
	return "";
}

// The title of the header that shows an aesthetic, as a JSON string: the last
// LABEL of the aesthetic, or else its source expression.
string HeaderTitleJson(const VisualizeStatement &stmt, const string &aesthetic) {
	string title_json = "\"" + JsonEscape(SourceTitle(stmt, aesthetic)) + "\"";
	for (const auto &scale : stmt.scales) {
		if (scale.sub_object == "axis" && scale.property == "title" &&
		    StringUtil::CIEquals(scale.aesthetic, aesthetic)) {
			title_json = scale.value_json;
		}
	}
	return title_json;
}

// `,"title":<title>` for the header of a FACET BY aesthetic ("facet", "facet2").
string FacetTitleMember(const VisualizeStatement &stmt, const string &aesthetic) {
	return ",\"title\":" + HeaderTitleJson(stmt, aesthetic);
}

// Give a title to each facet channel that a mark wrote for an aesthetic. This
// pass runs last. A title is free text, and the passes before this one find
// the end of a channel object by its first '}'.
string ApplyHeaderTitles(string layer_body, const VisualizeStatement &stmt) {
	for (const auto &a : stmt.aesthetics) {
		size_t open_brace = FindFacetChannel(layer_body, a.aesthetic);
		if (open_brace == string::npos) {
			continue;
		}
		size_t close_brace = layer_body.find('}', open_brace + 1);
		if (close_brace == string::npos) {
			continue;
		}
		layer_body.insert(close_brace, ",\"title\":" + HeaderTitleJson(stmt, a.aesthetic));
	}
	return layer_body;
}

// Inject channel sub-objects (e.g. `,"scale":{...}` for TO/ZERO/DOMAIN,
// `,"axis":{...}` for LABEL) into each encoding channel that has at least one
// matching ScaleSpec. Relies on the current encoding format using only
// primitive sub-properties at this point (no nested objects), so the first '}'
// after the channel's opening '{' is its closing brace. Multiple ScaleSpec
// entries on the same (channel, sub_object) merge into one block; multiple
// sub_objects on the same channel each produce their own block.
// An entry with sub_object == "" is a property of the channel object itself,
// such as "bin":true. It is written at most once per channel. It is skipped
// when the channel object already has that key.
string ApplyScales(string layer_body, const vector<ScaleSpec> &scales) {
	// channel → sub_object → "k1":v1,"k2":v2  (within-block insertion order preserved)
	std::map<string, std::map<string, string>> by_channel;
	std::vector<string> channel_order;
	std::map<string, std::vector<string>> sub_obj_order; // per-channel sub_object insertion order
	std::map<string, std::vector<string>> direct_keys;   // per-channel direct property names written so far
	std::map<string, std::vector<string>> direct_entries; // the same properties as "key":value text
	for (const auto &scale : scales) {
		if (scale.property.empty()) {
			continue; // the entry of VIA linear: it marks the channel and writes nothing
		}
		string entry = "\"" + scale.property + "\":" + scale.value_json;
		if (scale.sub_object.empty()) {
			// A direct property of the channel. It is written once per channel.
			auto &keys = direct_keys[scale.aesthetic];
			if (std::find(keys.begin(), keys.end(), scale.property) != keys.end()) {
				continue;
			}
			keys.push_back(scale.property);
			direct_entries[scale.aesthetic].push_back(entry);
		} else {
			auto &props = by_channel[scale.aesthetic][scale.sub_object];
			if (!props.empty()) {
				props += ",";
			}
			props += entry;
		}
		auto &ch_subs = sub_obj_order[scale.aesthetic];
		if (std::find(ch_subs.begin(), ch_subs.end(), scale.sub_object) == ch_subs.end()) {
			ch_subs.push_back(scale.sub_object);
		}
		if (std::find(channel_order.begin(), channel_order.end(), scale.aesthetic) ==
		    channel_order.end()) {
			channel_order.push_back(scale.aesthetic);
		}
	}
	for (const auto &channel : channel_order) {
		if (FindFacetChannel(layer_body, channel) != string::npos) {
			// The mark shows this aesthetic as a facet header (a violin's x). A
			// header has no scale and no axis, and the channel of that name is
			// not the aesthetic. ApplyHeaderTitles writes the LABEL. The other
			// options do not apply.
			continue;
		}
		// The clause names the aesthetic; the encoding key is the Vega-Lite
		// channel, which differs for linewidth and linetype (#94).
		string needle = "\"" + ggsql::VegaChannelName(channel) + "\":{";
		size_t pos = layer_body.find(needle);
		if (pos == string::npos) {
			continue; // channel not mapped → silently ignore
		}
		size_t open_brace = pos + needle.size() - 1;
		size_t close_brace = layer_body.find('}', open_brace + 1);
		if (close_brace == string::npos) {
			continue;
		}
		string injection;
		for (const auto &sub_obj : sub_obj_order[channel]) {
			if (!sub_obj.empty()) {
				injection += ",\"" + sub_obj + "\":{" + by_channel[channel][sub_obj] + "}";
				continue;
			}
			// Direct properties. The channel may have a key already, as a
			// histogram's x has "bin":true. Then the key stays as it is.
			string channel_text = layer_body.substr(open_brace, close_brace - open_brace);
			for (const auto &entry : direct_entries[channel]) {
				string key = entry.substr(0, entry.find(':') + 1);
				if (channel_text.find(key) == string::npos) {
					injection += "," + entry;
				}
			}
		}
		layer_body.insert(close_brace, injection);
	}
	return layer_body;
}

// Build the Vega-Lite title block. Returns "" if no title is set. The block is
// always emitted as a TitleParams object (not a bare string) so that subtitle
// can be added without changing the shape; this keeps fixture output stable.
string BuildTitleBlock(const VisualizeStatement &stmt) {
	if (stmt.title.empty()) {
		return "";
	}
	string out = ",\"title\":{\"text\":\"" + JsonEscape(stmt.title) + "\"";
	if (!stmt.subtitle.empty()) {
		out += ",\"subtitle\":\"" + JsonEscape(stmt.subtitle) + "\"";
	}
	out += "}";
	return out;
}

// One column of the data of a layer: its name and its SQL type.
struct LayerColumn {
	string name;
	LogicalType type;
};

// The columns that a layer SQL returns. The text is bound on the connection of
// the statement, so a temporary table and a table of the open transaction are
// found. Nothing is run. The result is empty when the text does not bind, for
// example when the table does not exist yet. The channels then keep their
// defaults, and the error comes when the layer SQL is run, as it did before
// this function existed (#39).
vector<LayerColumn> DescribeLayerSql(ClientContext &context, const string &sql) {
	vector<LayerColumn> columns;
	try {
		// The parser takes the options of the connection. On 2.0 it reads
		// them from the context, and the 1.x accessor is private there.
#ifdef STATS_DUCK_DUCKDB_V2
		Parser parser(context);
#else
		Parser parser(context.GetParserOptions());
#endif
		parser.ParseQuery(sql);
		if (parser.statements.size() != 1 || parser.statements[0]->type != StatementType::SELECT_STATEMENT) {
			return columns;
		}
		auto binder = Binder::CreateBinder(context);
		auto bound = binder->Bind(*parser.statements[0]);
		for (idx_t i = 0; i < bound.names.size() && i < bound.types.size(); i++) {
			columns.push_back({compat::Str(bound.names[i]), bound.types[i]});
		}
	} catch (const Exception &ex) {
		// An error of the user's SQL is not ours to report here. A fault of
		// DuckDB itself, a cancelled query and a lack of memory are.
		switch (ErrorData(ex).Type()) {
		case ExceptionType::INTERNAL:
		case ExceptionType::FATAL:
		case ExceptionType::INTERRUPT:
		case ExceptionType::OUT_OF_MEMORY:
			throw;
		default:
			columns.clear();
			break;
		}
	}
	return columns;
}

// The Vega-Lite type that fits a SQL type, or nullptr when the default of the
// channel stands. A number keeps the default. So does a TIME: it has no date,
// and Vega-Lite reads a temporal value as a date.
const char *VegaTypeOfColumn(const LogicalType &type) {
	switch (type.id()) {
	case LogicalTypeId::VARCHAR:
	case LogicalTypeId::BOOLEAN:
	case LogicalTypeId::ENUM:
	case LogicalTypeId::UUID:
		return "nominal";
	case LogicalTypeId::DATE:
	case LogicalTypeId::TIMESTAMP:
	case LogicalTypeId::TIMESTAMP_SEC:
	case LogicalTypeId::TIMESTAMP_MS:
	case LogicalTypeId::TIMESTAMP_NS:
	case LogicalTypeId::TIMESTAMP_TZ:
		return "temporal";
	default:
		return nullptr;
	}
}

// The type value of the channel that holds the field key at `field_pos`. The
// channel blocks are flat when this runs (before ApplyScales), so the first
// '}' after the key closes the channel. Returns false when the channel has no
// type.
bool FindChannelType(const string &layer_body, size_t field_pos, size_t &value_start, size_t &value_end,
                     size_t &close_brace) {
	close_brace = layer_body.find('}', field_pos);
	if (close_brace == string::npos) {
		return false;
	}
	const string type_key = "\"type\":\"";
	size_t type_pos = layer_body.find(type_key, field_pos);
	if (type_pos == string::npos || type_pos >= close_brace) {
		return false;
	}
	value_start = type_pos + type_key.size();
	value_end = layer_body.find('"', value_start);
	return value_end != string::npos && value_end < close_brace;
}

// Give each channel the type that fits the column it reads (#39). The marks
// write "quantitative" for x, y and the other number channels without a look
// at the data. A text column there has no numeric extent, and the chart came
// out empty.
//
// Only a channel that is quantitative so far changes. A type that the mark
// chose for another reason stays: the ordinal x of a bar, the nominal column
// of a violin. A binned channel stays too, because Vega-Lite bins numbers.
// The match is on the field, as in ApplyTypeOverrides, so a computed axis
// (the `value` and `density` of a density) is never touched.
//
// Runs before ApplyTypeOverrides, so a `:type` suffix, a VIA and a BINNED
// still decide.
string ApplyColumnTypes(string layer_body, const vector<LayerColumn> &columns) {
	for (const auto &column : columns) {
		const char *vega_type = VegaTypeOfColumn(column.type);
		if (!vega_type) {
			continue;
		}
		const string needle = "\"field\":\"" + column.name + "\"";
		size_t field_pos = 0;
		while ((field_pos = layer_body.find(needle, field_pos)) != string::npos) {
			size_t value_start, value_end, close_brace;
			size_t next = field_pos + needle.size();
			if (FindChannelType(layer_body, field_pos, value_start, value_end, close_brace) &&
			    layer_body.compare(value_start, value_end - value_start, "quantitative") == 0) {
				size_t open_brace = layer_body.rfind('{', field_pos);
				bool binned = open_brace != string::npos &&
				              layer_body.substr(open_brace, close_brace - open_brace).find("\"bin\":") != string::npos;
				if (!binned) {
					layer_body.replace(value_start, value_end - value_start, vega_type);
				}
			}
			field_pos = next;
		}
	}
	return layer_body;
}

// The columns of each layer SQL of one statement. Layers often share their
// SQL (a boxplot with its points), and each text is bound once.
struct LayerColumnCache {
	vector<pair<string, vector<LayerColumn>>> entries;

	vector<LayerColumn> Get(ClientContext &context, const string &sql) {
		for (const auto &entry : entries) {
			if (entry.first == sql) {
				return entry.second;
			}
		}
		entries.emplace_back(sql, DescribeLayerSql(context, sql));
		return entries.back().second;
	}
};

// Replace the rendered "type":"..." with the user's override, targeting the
// channel whose "field" is the aesthetic — not the channel that happens to
// share its name. The two differ in transform marks: violin renders the x
// aesthetic as the `column` facet while its literal `x` channel is the
// computed KDE density sweep (retyping that to nominal shatters the axis into
// one band per density sample). For every direct mark BuildChannel emits the
// aesthetic as the field under the channel's Vega-Lite name (`strokeWidth` for
// `linewidth`), so matching on the field is also what lets a `:type` suffix
// reach the renamed channels (#94). Aesthetics whose
// values only feed a transform (violin/density y, histogram's count axis)
// render no field and the override is silently ignored, same as an unmapped
// channel. Runs before ApplyScales, so channel blocks are still flat — the
// first '}' after the field key closes its channel.
string ApplyTypeOverrides(string layer_body, const vector<TypeOverride> &overrides) {
	for (const auto &ov : overrides) {
		string needle = "\"field\":\"" + ov.aesthetic + "\"";
		size_t field_pos = layer_body.find(needle);
		if (field_pos == string::npos) {
			continue; // aesthetic not rendered as a field → silently ignore
		}
		size_t value_start, value_end, close_brace;
		if (!FindChannelType(layer_body, field_pos, value_start, value_end, close_brace)) {
			continue;
		}
		layer_body.replace(value_start, value_end - value_start, ov.type);
	}
	return layer_body;
}

// The user's `:type` overrides, plus `quantitative` for each channel that has
// a SCALE ... VIA or SCALE BINNED and no override. Vega-Lite drops an explicit
// scale type that does not fit the field's type, and color, fill and stroke
// are nominal in our channel table. A `:type` suffix therefore takes
// precedence over VIA.
vector<TypeOverride> EffectiveTypeOverrides(const VisualizeStatement &stmt) {
	vector<TypeOverride> result = stmt.type_overrides;
	for (const auto &scale : stmt.scales) {
		if (scale.via.empty() && !scale.binned) {
			continue;
		}
		bool seen = false;
		for (const auto &ov : result) {
			if (ov.aesthetic == scale.aesthetic) {
				seen = true;
				break;
			}
		}
		if (!seen) {
			result.push_back({scale.aesthetic, "quantitative"});
		}
	}
	return result;
}

// Vega-Lite bins in the data's own units, so a binned channel and a
// histogram's x take no transform other than linear.
void CheckBinnedTransforms(const VisualizeStatement &stmt) {
	for (const auto &binned : stmt.scales) {
		if (!binned.binned) {
			continue;
		}
		for (const auto &scale : stmt.scales) {
			if (scale.aesthetic == binned.aesthetic && !scale.via.empty() && scale.via != "linear") {
				throw InvalidInputException("visualize: SCALE BINNED " + binned.aesthetic + " cannot take VIA " +
				                            scale.via + ": Vega-Lite bins on a linear scale");
			}
		}
	}
	for (const auto &layer : stmt.layers) {
		if (!StringUtil::CIEquals(layer.mark, "histogram")) {
			continue;
		}
		for (const auto &scale : stmt.scales) {
			if (scale.aesthetic == "x" && !scale.via.empty() && scale.via != "linear") {
				throw InvalidInputException("visualize: SCALE x VIA " + scale.via +
				                            " cannot apply to the histogram's x, which Vega-Lite bins on a linear "
				                            "scale; transform the column in the mapping instead");
			}
		}
	}
}

// Every spec starts with the address of the Vega-Lite JSON schema. A client
// reads it to tell a Vega-Lite spec from a Vega spec, and vega-embed logs a
// warning when its major version is not the major version of the Vega-Lite
// that draws the chart. The specs are the same for v5 and v6 (#40).
const char *const kSpecOpen = R"({"$schema":"https://vega.github.io/schema/vega-lite/v6.json",)";

CompiledResult Compile(ClientContext &context, const VisualizeStatement &stmt) {
	if (stmt.layers.empty()) {
		throw InvalidInputException("visualize: at least one DRAW clause is required");
	}
	CheckBinnedTransforms(stmt);
	const vector<TypeOverride> type_overrides = EffectiveTypeOverrides(stmt);
	string projected_sql = BuildProjectedSql(stmt);
	bool faceted = HasFacet(stmt);
	bool faceted_2d = Has2DFacet(stmt);
	string facet_block;
	// A facet header takes the source expression as its title (#48).
	const string facet_title = FacetTitleMember(stmt, "facet");
	if (faceted_2d) {
		// 2D grid: row × column. Vega-Lite's facet operator with both `row` and
		// `column` sub-channels.
		facet_block = "\"facet\":{\"row\":{\"field\":\"facet\",\"type\":\"nominal\"" + facet_title +
		              "},\"column\":{\"field\":\"facet2\",\"type\":\"nominal\"" +
		              FacetTitleMember(stmt, "facet2") + "}},\"spec\":";
	} else if (faceted) {
		if (stmt.facet_layout == "rows") {
			facet_block = "\"facet\":{\"row\":{\"field\":\"facet\",\"type\":\"nominal\"" + facet_title +
			              "}},\"spec\":";
		} else if (stmt.facet_layout == "cols") {
			facet_block = "\"facet\":{\"column\":{\"field\":\"facet\",\"type\":\"nominal\"" + facet_title +
			              "}},\"spec\":";
		} else {
			facet_block =
			    "\"facet\":{\"field\":\"facet\",\"type\":\"nominal\"" + facet_title + "},\"spec\":";
		}
	}
	CompiledResult out;
	LayerColumnCache layer_columns;

	string title_block = BuildTitleBlock(stmt);

	if (stmt.layers.size() == 1) {
		// Single layer: emit canonical Vega-Lite single-view shape (top-level
		// data + mark + encoding). When faceted, wrap mark/encoding inside a
		// `spec` sibling of `facet`.
		const string layer_name = "layer_0";
		MarkResult rendered = RenderLayer(context, stmt, stmt.layers[0], projected_sql);
		rendered.layer_body =
		    ApplyColumnTypes(std::move(rendered.layer_body), layer_columns.Get(context, rendered.data_sql));
		rendered.layer_body = ApplyTypeOverrides(std::move(rendered.layer_body), type_overrides);
		rendered.layer_body = ApplyScales(std::move(rendered.layer_body), stmt.scales);
		rendered.layer_body = ApplyHeaderTitles(std::move(rendered.layer_body), stmt);

		string spec = kSpecOpen;
		spec += R"("data":{"name":")";
		spec += layer_name;
		spec += R"("},)";
		if (faceted) {
			spec += facet_block;
			spec += "{";
			spec += rendered.layer_body;
			spec += "}";
		} else {
			spec += rendered.layer_body;
		}
		spec += title_block;
		spec += "}";

		out.spec_json = std::move(spec);
		out.layer_sqls.emplace_back(layer_name, std::move(rendered.data_sql));
		return out;
	}

	// Multi-layer: emit Vega-Lite layer:[...] array. When faceted, wrap the
	// layer array in a `spec` sibling of `facet`.
	string layer_array = R"("layer":[)";
	for (size_t i = 0; i < stmt.layers.size(); i++) {
		if (i > 0) {
			layer_array += ",";
		}
		string layer_name = "layer_" + std::to_string(i);
		MarkResult rendered = RenderLayer(context, stmt, stmt.layers[i], projected_sql);
		rendered.layer_body =
		    ApplyColumnTypes(std::move(rendered.layer_body), layer_columns.Get(context, rendered.data_sql));
		rendered.layer_body = ApplyTypeOverrides(std::move(rendered.layer_body), type_overrides);
		rendered.layer_body = ApplyScales(std::move(rendered.layer_body), stmt.scales);
		rendered.layer_body = ApplyHeaderTitles(std::move(rendered.layer_body), stmt);
		layer_array += R"({"data":{"name":")";
		layer_array += layer_name;
		layer_array += R"("},)";
		layer_array += rendered.layer_body;
		layer_array += "}";
		out.layer_sqls.emplace_back(layer_name, std::move(rendered.data_sql));
	}
	layer_array += "]";

	string spec = kSpecOpen;
	if (faceted) {
		spec += facet_block;
		spec += "{";
		spec += layer_array;
		spec += "}";
	} else {
		spec += layer_array;
	}
	spec += title_block;
	spec += "}";
	out.spec_json = std::move(spec);
	return out;
}

Value BuildLayerSqlsMap(const vector<pair<string, string>> &pairs) {
	InsertionOrderPreservingMap<string> kv;
	for (const auto &p : pairs) {
		kv.insert(p.first, p.second);
	}
	return Value::MAP(kv);
}

//===--------------------------------------------------------------------===//
// Parser extension: parse_function -> plan_function -> result TableFunction
//===--------------------------------------------------------------------===//
struct GgsqlParseData : public ParserExtensionParseData {
	VisualizeStatement stmt;

	explicit GgsqlParseData(VisualizeStatement stmt_p) : stmt(std::move(stmt_p)) {
	}

	unique_ptr<ParserExtensionParseData> Copy() const override {
		return make_uniq<GgsqlParseData>(stmt);
	}
	string ToString() const override {
		return "VISUALIZE statement";
	}
};

struct GgsqlResultBindData : public TableFunctionData {
	string spec;
	vector<pair<string, string>> layer_sqls;

	GgsqlResultBindData(string spec_p, vector<pair<string, string>> layer_sqls_p)
	    : spec(std::move(spec_p)), layer_sqls(std::move(layer_sqls_p)) {
	}
};

struct GgsqlResultState : public GlobalTableFunctionState {
	bool emitted = false;
};

unique_ptr<FunctionData> GgsqlResultBind(ClientContext &, TableFunctionBindInput &input,
                                         vector<LogicalType> &return_types, compat::BindNames &names) {
	names.emplace_back("spec");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("layer_sqls");
	return_types.emplace_back(LogicalType::MAP(LogicalType::VARCHAR, LogicalType::VARCHAR));

	string spec = input.inputs[0].GetValue<string>();

	vector<pair<string, string>> pairs;
	auto &map_value = input.inputs[1];
	auto &map_entries = ListValue::GetChildren(map_value);
	for (auto &entry : map_entries) {
		auto &kv = StructValue::GetChildren(entry);
		pairs.emplace_back(kv[0].GetValue<string>(), kv[1].GetValue<string>());
	}
	return make_uniq<GgsqlResultBindData>(std::move(spec), std::move(pairs));
}

unique_ptr<GlobalTableFunctionState> GgsqlResultInit(ClientContext &, TableFunctionInitInput &) {
	return make_uniq<GgsqlResultState>();
}

void GgsqlResultFunc(ClientContext &, TableFunctionInput &data_p, DataChunk &output) {
	auto &bind = data_p.bind_data->Cast<GgsqlResultBindData>();
	auto &state = data_p.global_state->Cast<GgsqlResultState>();
	if (state.emitted) {
		compat::SetCardinality(output, 0);
		return;
	}
	output.data[0].SetValue(0, Value(bind.spec));
	output.data[1].SetValue(0, BuildLayerSqlsMap(bind.layer_sqls));
	compat::SetCardinality(output, 1);
	state.emitted = true;
}

static ParserExtensionParseResult GgsqlParseString(ParserExtensionInfo *, const string &query) {
	// Ownership is decided on the grammar's own tokens, so the claim and the
	// parser agree about comments, string literals and parentheses (#86). A
	// statement that is not ours is handed back, and DuckDB's own error for
	// it stands. The tokenizer skips leading comments and whitespace and
	// drops the trailing semicolon, so the text goes in as DuckDB passed it.
	if (!IsVisualizeStatement(query)) {
		return ParserExtensionParseResult();
	}
	auto parsed = ParseGgsql(query);
	if (!parsed.success) {
		return ParserExtensionParseResult(parsed.error);
	}
	return ParserExtensionParseResult(make_uniq<GgsqlParseData>(std::move(parsed.stmt)));
}

ParserExtensionPlanResult GgsqlPlan(ParserExtensionInfo *, ClientContext &context,
                                    unique_ptr<ParserExtensionParseData> parse_data) {
	auto &data = (GgsqlParseData &)*parse_data;
	auto compiled = Compile(context, data.stmt);

	TableFunction tf;
	tf.name = "visualize_result";
	compat::AddArgument(tf, LogicalType::VARCHAR);
	compat::AddArgument(tf, LogicalType::MAP(LogicalType::VARCHAR, LogicalType::VARCHAR));
	tf.bind = GgsqlResultBind;
	tf.init_global = GgsqlResultInit;
	tf.function = GgsqlResultFunc;

	ParserExtensionPlanResult result;
	result.function = std::move(tf);
	result.parameters.emplace_back(Value(compiled.spec_json));
	result.parameters.emplace_back(BuildLayerSqlsMap(compiled.layer_sqls));
	result.requires_valid_transaction = false;
	result.return_type = StatementReturnType::QUERY_RESULT;
	return result;
}

// The parse callback's input changed in DuckDB v2.0. A 1.x parser extension
// received the statement text, once DuckDB's own parser had rejected it. On
// v2.0 it receives the remaining tokens of the whole query instead, each
// carrying its text but not its position, and it must report how many of
// them it consumed. The adapter below finds where this statement ends (the
// first terminator, or the end-of-input sentinel that always closes the
// view), rebuilds the statement text from the tokens, and hands that text
// to the shared body. On success it claims the statement and its
// terminator, as DuckDB's own top-level statements do. A result that is
// not ours claims nothing, so the original syntax error surfaces. An error
// of ours is reported as such.
//
// The rebuilt text uses conventional spacing, not the user's. One space
// goes between tokens, with these exceptions: none before , ) ] } ; :: .
// and none after ( [ { . :: : ; none between a word and the ( that opens
// its argument list, or the : that starts its type override, unless the
// word is a clause keyword (AS, IN, FROM and so on); and none after a sign
// that cannot be a binary operator because nothing that ends an operand
// comes before it. The layer SQL that VISUALIZE reports on 2.0 shows this
// spacing. Comments never reach the view, and a quoted literal is one
// token, so neither is affected.
#ifdef STATS_DUCK_DUCKDB_V2
static bool NoSpaceBefore(const string &text) {
	return text == "," || text == ")" || text == "]" || text == "}" || text == ";" || text == "::" || text == ".";
}

static bool NoSpaceAfter(const string &text) {
	return text == "(" || text == "[" || text == "{" || text == "." || text == "::" || text == ":";
}

static bool IsWordToken(const string &text) {
	if (text.empty()) {
		return false;
	}
	char c = text[0];
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '"';
}

// A keyword that opens or separates clauses. It is written with a space
// before a ( or a :, and it cannot end an operand, so a sign after it is
// unary. The list covers SQL and the VISUALIZE grammar; a word not in it
// is read as an identifier or a function name.
static bool IsClauseKeyword(const string &text) {
	if (IsVisualizeKeyword(text)) {
		return true; // both spellings, defined once in ggsql_grammar.hpp (#86)
	}
	static const char *const kWords[] = {
	    "AS",        "IN",       "FROM",   "WHERE",  "AND",    "OR",        "NOT",   "ON",        "BY",
	    "SELECT",    "VALUES",   "EXISTS", "JOIN",   "THEN",   "ELSE",      "WHEN",  "OVER",      "BETWEEN",
	    "LIKE",      "ILIKE",    "IS",     "WITH",   "HAVING", "LIMIT",     "OFFSET", "UNION",    "EXCEPT",
	    "INTERSECT", "ALL",      "DISTINCT", "CASE", "END",    "USING",     "ANY",   "SOME",      "INTO",
	    "GROUP",     "ORDER",    "RETURNING", "SET", "DRAW",   "FACET",     "SCALE", "TITLE", "MATERIALIZED",
	    "SUBTITLE",  "DOMAIN",   "LABEL",  "TO",     "ROWS",   "COLUMNS",   "ZERO",  "RETURN",    "SETTING",  "VIA",
	    "BINNED"};
	auto upper = StringUtil::Upper(text);
	for (auto word : kWords) {
		if (upper == word) {
			return true;
		}
	}
	return false;
}

// Whether a token can end an operand: a number, a string, a closing
// bracket, or a word that is not a clause keyword. A sign after one is a
// binary operator and keeps its spaces.
static bool EndsOperand(const SimpleToken &token) {
	if (token.type == TokenType::NUMBER_LITERAL || token.type == TokenType::STRING_LITERAL) {
		return true;
	}
	auto &text = token.text;
	if (text == ")" || text == "]" || text == "}") {
		return true;
	}
	return IsWordToken(text) && !IsClauseKeyword(text);
}

static ParserExtensionParseResult GgsqlParse(ParserExtensionInfo *info, const vector<SimpleToken> &tokens) {
	idx_t end = 0;
	while (end < tokens.size()) {
		auto type = tokens[end].type;
		if (type == TokenType::TERMINATOR || type == TokenType::END_OF_INPUT ||
		    type == TokenType::END_OF_INPUT_AUTOCOMPLETE) {
			break;
		}
		end++;
	}
	string query;
	const SimpleToken *previous = nullptr;
	const SimpleToken *before_previous = nullptr;
	for (idx_t i = 0; i < end; i++) {
		auto &token = tokens[i];
		auto &text = token.text;
		if (token.type == TokenType::COMMENT || text.empty()) {
			continue;
		}
		if (previous) {
			auto &prev = previous->text;
			bool space = !NoSpaceBefore(text) && !NoSpaceAfter(prev);
			if (space && (text == "(" || text == ":") && IsWordToken(prev) && !IsClauseKeyword(prev)) {
				space = false;
			}
			if (space && (prev == "-" || prev == "+") && (!before_previous || !EndsOperand(*before_previous))) {
				space = false;
			}
			if (space) {
				query += ' ';
			}
		}
		query += text;
		before_previous = previous;
		previous = &token;
	}
	auto result = GgsqlParseString(info, query);
	switch (result.type) {
	case ParserExtensionResultType::PARSE_SUCCESSFUL:
		// The statement and its terminator; the sentinel counts as one too.
		result.consumed_tokens = NumericCast<int64_t>(end < tokens.size() ? end + 1 : end);
		break;
	case ParserExtensionResultType::DISPLAY_EXTENSION_ERROR:
		result.consumed_tokens = -1;
		break;
	default:
		result.consumed_tokens = 0;
		break;
	}
	return result;
}
#else
static ParserExtensionParseResult GgsqlParse(ParserExtensionInfo *info, const string &query) {
	return GgsqlParseString(info, query);
}
#endif

class GgsqlParserExtension : public ParserExtension {
public:
	GgsqlParserExtension() {
		parse_function = GgsqlParse;
		plan_function = GgsqlPlan;
	}
};

} // namespace

} // namespace ggsql

void RegisterGgsql(ExtensionLoader &loader) {
	auto &db = loader.GetDatabaseInstance();
	auto &config = DBConfig::GetConfig(db);
#ifdef STATSDUCK_DUCKDB_HAS_CALLBACK_MANAGER
	config.GetCallbackManager().Register(ggsql::GgsqlParserExtension()); // DuckDB v1.5.x+
#else
	config.parser_extensions.push_back(ggsql::GgsqlParserExtension()); // DuckDB ≤ v1.4.x
#endif
}

} // namespace duckdb
