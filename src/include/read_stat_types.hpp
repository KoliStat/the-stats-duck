#pragma once

#include "duckdb.hpp"

extern "C" {
#include "readstat.h"
}

namespace duckdb {

// Epoch offsets (days from Unix epoch 1970-01-01)
constexpr int32_t SAS_EPOCH_OFFSET = -3653;   // 1960-01-01
constexpr int32_t SPSS_EPOCH_OFFSET = -141428; // 1582-10-14
constexpr int32_t STATA_EPOCH_OFFSET = -3653;  // 1960-01-01

//! Where a file starts to count dates, and in which unit. The type of the file
//! decides this, not the display format of a column: DATETIME20 is a format of SAS
//! and of SPSS (#111).
enum class StatDateSystem : uint8_t {
	SAS,  //!< dates in days, datetimes in seconds, since 1960-01-01
	SPSS, //!< dates and datetimes in seconds since 1582-10-14
	STATA //!< dates in days, datetimes in milliseconds, since 1960-01-01
};

//! The date system of a file format such as "sas7bdat", "xpt", "sav", "por" or "dta"
StatDateSystem DateSystemOfFile(const string &file_format);

//! Map a ReadStat variable type + format string to a DuckDB LogicalType
LogicalType MapReadStatType(readstat_type_t type, const char *format, StatDateSystem date_system);

//! Replaces bytes that are not valid UTF-8 with U+FFFD.
std::string SanitizeUtf8(const char *data, size_t len);

//! Write a ReadStat value into a DuckDB vector at the given row, handling type conversion.
//! Caller must check for missing values before calling this.
void WriteReadStatValue(readstat_value_t value, readstat_variable_t *variable, const LogicalType &target_type,
                        StatDateSystem date_system, Vector &vec, idx_t row);

} // namespace duckdb
