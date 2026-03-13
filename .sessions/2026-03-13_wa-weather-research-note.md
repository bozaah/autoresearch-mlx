# WA Weather Research Note

- Date: 2026-03-13
- Topic: WA-specific agronomic framing for the next weather feature pass
- Goal: Capture the research basis for moving from simple seasonal totals toward WA-relevant timing and stress features

## Research Summary

- DPIRD tools and guidance treat the relevant pre-season and season windows in a way that aligns with WA grainbelt agronomy:
  - summer rainfall commonly starts from `1 Nov` of the previous year
  - growing-season rainfall is commonly framed around `May-Oct`
  - some DPIRD tools also use `Apr-Sep` depending on the purpose
- DPIRD explicitly treats summer rainfall as a proxy for stored soil water at the start of the growing season.
- DPIRD also notes that rainfall timing and event structure matter, not just totals.
- GRDC seasonal-variability material for the WA grainbelt highlights the relevance of:
  - break of season
  - `Nov-Mar` rainfall
  - `Apr-Oct` rainfall
  - hot days in `Aug-Nov`
  - frost-risk nights in `Aug-Oct`

## Sources

- DPIRD Potential Yield Tool:
  - https://www.dpird.wa.gov.au/online-tools/rain-and-irrigation-calculators/potential-yield-tool/
- DPIRD Rainfall to Date Tool:
  - https://www.dpird.wa.gov.au/online-tools/rain-and-irrigation-calculators/rainfall-to-date-tool/
- DPIRD Wheat in Western Australia:
  - https://www.dpird.wa.gov.au/businesses/plant-and-crop-farming/grains/wheat/
- GRDC seasonal variability update paper:
  - https://grdc.com.au/resources-and-publications/grdc-update-papers/tab-content/grdc-update-papers/2025/02/effective-fungal-pathogen-monitoring-in-grain-crops-with-sporescout/seasonal-variability-in-the-south-west-land-division-whats-in-store-for-2025

## Implications For This Repo

- The compact weather pass was the right first move:
  - in-season rainfall
  - out-of-season rainfall
  - in-season ETo
- But the next WA-relevant improvement should probably come from daily-derived timing and stress features rather than more raw monthly totals.

## Recommended WA-Relevant Feature Families

- Break date:
  - first date after `25 Apr` where rainfall over `3 days >= 15 mm`
- False break:
  - a break event followed by weak follow-up rain or a long dry spell
- Summer water setup:
  - `Nov-Mar` rainfall
  - optional stored-soil-water proxy
- Growing-season water:
  - `May-Oct` rainfall
  - early-season rainfall (`May-Jun`)
  - late-season rainfall (`Sep-Oct`)
- Drying-off / atmospheric demand:
  - `Sep-Oct` ETo or VPD
- Heat stress:
  - count of days `>32°C` in `Aug-Nov`
- Frost stress:
  - count of nights `<2°C` in `Aug-Oct`

## Proposed First Operational Definitions

- Break of season:
  - rainfall `>=15 mm` over `3 days` after `25 Apr`
- False break:
  - break occurs, then either:
    - `<10 mm` rain in the following `10 days`, or
    - a dry spell of `7+` days soon after break

## Notes On Confidence

- The WA season windows and break-of-season framing are directly supported by DPIRD and GRDC source material.
- The specific false-break operational rule above is a practical modeling proposal for this repo, not a quoted WA standard.

## Next Steps

- Keep the compact weather baseline as the current working model.
- Derive WA-specific daily features from the existing SILO raw cache.
- Compare:
  - compact seasonal totals only
  - compact seasonal totals plus break/false-break features
  - compact seasonal totals plus heat/frost timing features
