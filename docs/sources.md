# Public data and provenance

The source agencies are the US Census Bureau and the US Bureau of Economic Analysis (BEA). The numeric extracts were retrieved on 17 December 2026. The last included FT900 release was published on 8 December 2026. Every month in the extracts refers to the economic month. The associated release dates use US Eastern calendar days.

## Monthly trade reports

The [FT900 archive](https://www.census.gov/foreign-trade/Press-Release/ft900_index.html) contains joint Census Bureau and BEA releases of *U.S. International Trade in Goods and Services*. The project uses the total balance in Exhibit 1, seasonally adjusted, in current USD millions on a balance-of-payments basis. A positive value is a surplus. Divide by 1,000 to obtain the USD billions used in the results.

- [releases.csv](../data/releases.csv) lists 298 monthly issues from January 2002 through October 2026 with publication date, one-based PDF page, SHA-256, official URL and the previous figure identified as originally published.
- [vintages.csv](../data/vintages.csv) contains 9,079 combinations of issue month and observation month. Each Exhibit 1 contains 25 to 36 monthly balances. January 2000 is the earliest observation.
- The archive index had misdirected links for [July 2002](https://www.census.gov/foreign-trade/Press-Release/ft900/ft900_0207.pdf) and [August 2015](https://www.census.gov/foreign-trade/Press-Release/ft900/ft900_1508.pdf) at retrieval. The dated Census file paths lead to the correct tables. The extraction checks their reference months and adjacent reports.

The date comes from the embargo or release line on the cover, which can differ from both the server timestamp and the next scheduled release date. For example, BEA dates the [December 2024 issue](https://www.bea.gov/news/2025/us-international-trade-goods-and-services-december-and-annual-2024) to 5 February 2025. [BEA's October 2026 release](https://www.bea.gov/news/2026/us-international-trade-goods-and-services-october-2026) describes upcoming changes in publication format. The parser targets this fixed historical archive.

The [annual revision notes](https://www.census.gov/foreign-trade/Press-Release/final_revisions/index.html) explain changes to underlying goods and services statistics. The ledger ingests the values printed in each monthly issue. It does not reconstruct longer historical series published in other files. The follow-up vintage is exactly 12 monthly issues later and can be revised again. An archived report can also be corrected in place. The archive hashes and the consecutive-issue checks document what was observable in this reconstruction.

## Advance goods reports

The [Advance Economic Indicators archive](https://www.census.gov/econ/indicators/historical_data.html) supplies 117 reports from June 2016 through October 2026. [advance.csv](../data/advance.csv) records their dates, pages, hashes, URLs and first-column seasonally adjusted goods balances from Table 1, in current USD millions. These are on a Census basis. The [Census FAQ](https://www.census.gov/econ/indicators/faqs.html) describes the coverage and timing differences from FT900.

The archive identifies eight omitted reports. These cover November 2018, January and February 2019, September to November 2025, and January and February 2026. Seven fall within the evaluation window. For December 2025 both the [advance PDF](https://www.census.gov/econ/indicators/2025/advance_report2512.pdf) and the [FT900 PDF](https://www.census.gov/foreign-trade/Press-Release/ft900/ft900_2512.pdf) give 8.30 am EST on 19 February 2026. That advance value was unavailable for an earlier update.

## Rebuild the extract

The ordinary replay needs no PDFs, Excel software, API keys or network calls. For an independent source audit, install the optional packages and choose a cache outside this repository. The first command below installs the extraction dependencies. The second downloads the 415 archived reports unless matching cached files exist. The third checks 12 separate [official workbook archives](workbooks.csv) selected across 2005–2026.

```sh
python -m pip install -r requirements-sources.txt
python scripts/acquire.py --cache ../trade-cache
python scripts/check_workbooks.py --cache ../trade-cache
```

Add `--output ../rebuilt-trade-data` to the acquisition command to keep a verified copy in a new directory. Each PDF must match its recorded SHA-256. A source replacement stops the audit so it can be investigated. The extraction reads printed month rows, excludes cumulative totals, verifies the weekday and checks monetary identities within USD 1 million of rounding. Total balance must agree with exports minus imports and with goods plus services. The advance balance must agree with goods exports minus goods imports.

All 297 consecutive FT900 comparisons agree with the preceding issue's first-reported monthly balance. All 348 balance rows checked against the XLS and XLSX releases agree exactly. Those workbooks provide an independent extraction format for the same official observations. The [data manifest](../data/SHA256SUMS) covers the three numeric CSV files.

## Attribution and reuse

The repository includes selected federal statistics and derived estimates. It excludes raw reports, source workbooks, logos, classroom data and third-party text. The [Census Bureau citation policy](https://www.census.gov/about/policies/citation.html) describes source attribution. [BEA's reuse policy](https://www.bea.gov/about/policies-and-information/linking) states that its published information is generally in the public domain unless identified otherwise. [17 USC §105](https://uscode.house.gov/us/usc/t17/s105/) covers US government works. The analysis, decisions and conclusions are the author's responsibility. Neither agency endorses this project.
