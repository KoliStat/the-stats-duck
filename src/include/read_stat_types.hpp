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

// SAS leaves out 29 February in the years 4000 and 8000. The calendar of DuckDB
// has these days. So from 1 March 4000 on, a SAS day number is one day behind the
// count of DuckDB, and from 1 March 8000 on it is two days behind. pandas and haven
// correct for this in the same way (haven issue #728). SPSS and Stata files count
// with the calendar of DuckDB.
constexpr double SAS_DAY_MARCH_1_4000 = 745154;  // the SAS day number of 4000-03-01
constexpr double SAS_DAY_MARCH_1_8000 = 2206123; // the SAS day number of 8000-03-01

//! The 29 Februaries that SAS leaves out before a SAS value: 0, 1 or 2. The unit is
//! 1 for a date, in days, and 86400 for a datetime, in seconds.
inline int32_t SasSkippedLeapDays(double sas_value, double unit) {
	return (sas_value >= SAS_DAY_MARCH_1_4000 * unit ? 1 : 0) + (sas_value >= SAS_DAY_MARCH_1_8000 * unit ? 1 : 0);
}

//! The same count for a value in the calendar of DuckDB, counted from 1960-01-01.
//! SAS has no 29 February 4000 or 8000, so these two days count as 1 March.
inline int32_t SasSkippedLeapDaysForDuckDB(double duckdb_value, double unit) {
	return (duckdb_value >= (SAS_DAY_MARCH_1_4000 + 1) * unit ? 1 : 0) +
	       (duckdb_value >= (SAS_DAY_MARCH_1_8000 + 2) * unit ? 1 : 0);
}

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
