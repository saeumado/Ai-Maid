import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence
from urllib.parse import urljoin

import pandas as pd
import requests
from playwright.sync_api import Page, TimeoutError as PlaywrightTimeoutError, sync_playwright
from tqdm import tqdm


BASE_URL = "https://www.eaa.labour.gov.hk/en/search.html"
BASE_ORIGIN = "https://www.eaa.labour.gov.hk"
OUTPUT_CSV = "hk_agencies_full.csv"
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["Others"]
REQUEST_TIMEOUT = 20
PAGE_WAIT_MS = 1500


EXPECTED_COLUMNS = [
    "Licence No.",
    "Agency Name",
    "Address",
    "Phone",
    "Email",
    "Website",
    "Type",
]


HEADER_ALIASES = {
    "licenceno": "Licence No.",
    "licenseno": "Licence No.",
    "licencenumber": "Licence No.",
    "licensenumber": "Licence No.",
    "licencenumber.": "Licence No.",
    "licensenumber.": "Licence No.",
    "licencenumber#": "Licence No.",
    "licensenumber#": "Licence No.",
    "ealicenceno": "Licence No.",
    "ea licenceno": "Licence No.",
    "name": "Agency Name",
    "agencyname": "Agency Name",
    "nameinenglish": "Agency Name",
    "englishname": "Agency Name",
    "address": "Address",
    "addressinenglish": "Address",
    "englishaddress": "Address",
    "telephone": "Phone",
    "telephonenumber": "Phone",
    "phone": "Phone",
    "phoneno": "Phone",
    "email": "Email",
    "emailaddress": "Email",
    "website": "Website",
    "homepage": "Website",
    "webpage": "Website",
    "url": "Website",
}


API_CANDIDATES = [
    {
        "url": "https://www.eaa.labour.gov.hk/api/search",
        "params": {"page": 1, "size": 10000},
    },
    {
        "url": "https://www.eaa.labour.gov.hk/api/agency/search",
        "params": {"page": 1, "size": 10000},
    },
    {
        "url": "https://www.eaa.labour.gov.hk/api/employment-agency/search",
        "params": {"page": 1, "size": 10000},
    },
    {
        "url": "https://www.eaa.labour.gov.hk/en/api/search",
        "params": {"page": 1, "size": 10000},
    },
]


@dataclass
class ScrapeStats:
    source: str
    records: int


def normalize_spaces(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def slugify_header(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def classify_agency(record: Dict[str, str]) -> str:
    haystack = " ".join(
        normalize_spaces(record.get(key, "")).lower()
        for key in ("Agency Name", "Address", "Website")
    )

    type_a_terms = [
        "maid",
        "domestic helper",
        "domestichelpers",
        "helper",
        "helpers",
        "fdh",
        "foreign domestic",
        "housemaid",
        "house keeper",
        "housekeeper",
        "caregiver",
        "care giver",
    ]
    type_c_terms = [
        "executive",
        "headhunt",
        "headhunter",
        "search",
        "recruitment",
        "talent",
        "professional",
        "consulting",
        "advisory",
        "hr",
        "human resources",
    ]

    if any(term in haystack for term in type_a_terms):
        return "Type A: FDH Specialist"
    if any(term in haystack for term in type_c_terms):
        return "Type C: Executive/Professional Search"
    return "Type B: General Employment"


def empty_record() -> Dict[str, str]:
    return {column: "" for column in EXPECTED_COLUMNS if column != "Type"} | {"Type": ""}


def finalize_record(raw: Dict[str, Any]) -> Dict[str, str]:
    record = empty_record()

    for key, value in raw.items():
        cleaned_key = slugify_header(str(key))
        mapped = HEADER_ALIASES.get(cleaned_key)
        if mapped:
            record[mapped] = normalize_spaces(value)

    # Fallback guesses for APIs that use different field names.
    if not record["Licence No."]:
        for guess in ("licence_no", "license_no", "licenceNo", "licenseNo", "licNo", "eaLicenceNo"):
            if guess in raw and raw[guess]:
                record["Licence No."] = normalize_spaces(raw[guess])
                break

    if not record["Agency Name"]:
        for guess in ("agency_name", "name_en", "english_name", "agencyName", "name"):
            if guess in raw and raw[guess]:
                record["Agency Name"] = normalize_spaces(raw[guess])
                break

    if not record["Address"]:
        for guess in ("address_en", "english_address", "agencyAddress", "address"):
            if guess in raw and raw[guess]:
                record["Address"] = normalize_spaces(raw[guess])
                break

    if not record["Phone"]:
        for guess in ("phone", "telephone", "tel", "phoneNo", "telephoneNo"):
            if guess in raw and raw[guess]:
                record["Phone"] = normalize_spaces(raw[guess])
                break

    if not record["Email"]:
        for guess in ("email", "emailAddress"):
            if guess in raw and raw[guess]:
                record["Email"] = normalize_spaces(raw[guess])
                break

    if not record["Website"]:
        for guess in ("website", "url", "homepage", "webSite"):
            if guess in raw and raw[guess]:
                record["Website"] = normalize_spaces(raw[guess])
                break

    if record["Website"] and not re.match(r"^https?://", record["Website"], re.I):
        record["Website"] = "https://" + record["Website"].lstrip("/")

    record["Type"] = classify_agency(record)
    return record


def dedupe_records(records: Iterable[Dict[str, str]]) -> List[Dict[str, str]]:
    seen = set()
    deduped: List[Dict[str, str]] = []
    for record in records:
        key = (
            normalize_spaces(record.get("Licence No.", "")).lower(),
            normalize_spaces(record.get("Agency Name", "")).lower(),
            normalize_spaces(record.get("Address", "")).lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(record)
    return deduped


def unwrap_json_payload(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]

    if not isinstance(payload, dict):
        return []

    for key in (
        "data",
        "results",
        "items",
        "records",
        "content",
        "rows",
        "list",
        "payload",
    ):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
        if isinstance(value, dict):
            nested = unwrap_json_payload(value)
            if nested:
                return nested

    if all(not isinstance(value, (list, dict)) for value in payload.values()):
        return [payload]

    return []


def probe_api_endpoints() -> List[Dict[str, str]]:
    print("Phase 1: probing likely JSON endpoints...")
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/123.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json,text/plain,*/*",
            "Referer": BASE_URL,
        }
    )

    for candidate in API_CANDIDATES:
        url = candidate["url"]
        params = candidate.get("params", {})
        try:
            response = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if response.status_code >= 400:
                continue
            content_type = response.headers.get("content-type", "")
            if "json" not in content_type.lower():
                continue
            payload = response.json()
            raw_records = unwrap_json_payload(payload)
            records = [finalize_record(item) for item in raw_records]
            records = [r for r in records if r["Agency Name"] or r["Licence No."]]
            records = dedupe_records(records)
            if records:
                print(f"API hit succeeded: {url} ({len(records)} records)")
                return records
        except (requests.RequestException, json.JSONDecodeError):
            continue

    print("No working JSON endpoint found. Switching to browser fallback.")
    return []


def get_best_table_rows(page: Page) -> List[Dict[str, Any]]:
    script = """
    () => {
      const clean = (value) => (value || '').replace(/\\u00a0/g, ' ').replace(/\\s+/g, ' ').trim();
      const tables = [...document.querySelectorAll('table')];
      const extracted = tables.map((table) => {
        const headers = [...table.querySelectorAll('thead th, tr th')].map((th) => clean(th.innerText));
        const bodyRows = [...table.querySelectorAll('tbody tr')];
        const rows = (bodyRows.length ? bodyRows : [...table.querySelectorAll('tr')].slice(1)).map((tr) => {
          const cells = [...tr.querySelectorAll('td, th')].map((cell) => clean(cell.innerText));
          const links = [...tr.querySelectorAll('a[href]')].map((a) => a.href);
          return { cells, links };
        }).filter((row) => row.cells.some(Boolean));
        return { headers, rows };
      }).filter((item) => item.rows.length);

      extracted.sort((a, b) => b.rows.length - a.rows.length);
      return extracted[0] || { headers: [], rows: [] };
    }
    """
    return page.evaluate(script)


def row_to_record(headers: Sequence[str], row: Dict[str, Any]) -> Optional[Dict[str, str]]:
    cells = [normalize_spaces(cell) for cell in row.get("cells", [])]
    if not cells:
        return None

    record = empty_record()

    mapped_headers = [HEADER_ALIASES.get(slugify_header(header), "") for header in headers]
    if headers and len(headers) == len(cells) and any(mapped_headers):
        for mapped_header, cell in zip(mapped_headers, cells):
            if mapped_header:
                record[mapped_header] = cell
    else:
        labels = ("Licence No.", "Agency Name", "Address", "Phone", "Email", "Website")
        for index, label in enumerate(labels):
            if index < len(cells):
                record[label] = cells[index]

    if not record["Website"]:
        links = row.get("links", [])
        for href in links:
            href = normalize_spaces(href)
            if not href:
                continue
            if href.startswith("mailto:"):
                record["Email"] = record["Email"] or href.replace("mailto:", "", 1)
            elif href.startswith("http"):
                record["Website"] = href

    text_blob = " | ".join(cells)
    if not record["Email"]:
        email_match = re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", text_blob, re.I)
        if email_match:
            record["Email"] = email_match.group(0)
    if not record["Phone"]:
        phone_match = re.search(r"(?:\+?852[\s-]?)?(?:\d[\s-]?){8,12}", text_blob)
        if phone_match:
            record["Phone"] = normalize_spaces(phone_match.group(0))
    if not record["Licence No."]:
        licence_match = re.search(r"\b\d{4,6}\b", text_blob)
        if licence_match:
            record["Licence No."] = licence_match.group(0)

    if not record["Agency Name"] and len(cells) >= 2:
        record["Agency Name"] = cells[1]
    if not record["Address"] and len(cells) >= 3:
        record["Address"] = cells[2]

    record["Type"] = classify_agency(record)
    if not record["Agency Name"] and not record["Licence No."]:
        return None
    return record


def scrape_current_table(page: Page) -> List[Dict[str, str]]:
    table_data = get_best_table_rows(page)
    headers = [normalize_spaces(header) for header in table_data.get("headers", [])]
    records: List[Dict[str, str]] = []
    for row in table_data.get("rows", []):
        record = row_to_record(headers, row)
        if record:
            records.append(record)
    return records


def wait_for_results(page: Page) -> None:
    try:
        page.wait_for_load_state("networkidle", timeout=10000)
    except PlaywrightTimeoutError:
        pass

    for selector in ("table", "tbody tr", "tr"):
        try:
            page.wait_for_selector(selector, timeout=7000)
            return
        except PlaywrightTimeoutError:
            continue


def click_letter(page: Page, letter: str) -> None:
    candidates = [
        page.get_by_role("link", name=letter, exact=True),
        page.get_by_role("button", name=letter, exact=True),
        page.locator(f"text=\"{letter}\""),
    ]
    for locator in candidates:
        try:
            locator.first.click(timeout=4000)
            page.wait_for_timeout(PAGE_WAIT_MS)
            wait_for_results(page)
            return
        except Exception:
            continue
    raise RuntimeError(f"Could not trigger alphabet search for {letter}")


def next_page(page: Page) -> bool:
    candidates = [
        page.get_by_role("link", name=re.compile(r"next", re.I)),
        page.get_by_role("button", name=re.compile(r"next", re.I)),
        page.locator("a[rel='next']"),
        page.locator("text=/^>$/"),
        page.locator("text=/^Next$/i"),
    ]

    for locator in candidates:
        try:
            if locator.count() == 0:
                continue
            target = locator.first
            classes = normalize_spaces(target.get_attribute("class") or "")
            aria_disabled = normalize_spaces(target.get_attribute("aria-disabled") or "")
            if "disabled" in classes.lower() or aria_disabled.lower() == "true":
                continue
            target.click(timeout=3000)
            page.wait_for_timeout(PAGE_WAIT_MS)
            wait_for_results(page)
            return True
        except Exception:
            continue
    return False


def scrape_with_browser() -> List[Dict[str, str]]:
    print("Phase 2: scraping rendered pages with Playwright...")
    records: List[Dict[str, str]] = []

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(BASE_URL, wait_until="domcontentloaded", timeout=30000)
        wait_for_results(page)

        for letter in tqdm(LETTERS, desc="Alphabet"):
            try:
                click_letter(page, letter)
            except Exception as exc:
                print(f"Skipping letter {letter}: {exc}")
                continue

            page_index = 1
            while True:
                page_records = scrape_current_table(page)
                if page_records:
                    records.extend(page_records)
                    print(f"{letter} page {page_index}: {len(page_records)} rows")
                else:
                    print(f"{letter} page {page_index}: no rows detected")

                if not next_page(page):
                    break
                page_index += 1

            time.sleep(0.25)

        browser.close()

    return dedupe_records(records)


def save_csv(records: List[Dict[str, str]], output_path: str = OUTPUT_CSV) -> None:
    ordered_rows = []
    for record in records:
        row = {column: normalize_spaces(record.get(column, "")) for column in EXPECTED_COLUMNS}
        ordered_rows.append(row)

    df = pd.DataFrame(ordered_rows, columns=EXPECTED_COLUMNS)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")


def main() -> None:
    records = probe_api_endpoints()
    source = "api"

    if not records:
        records = scrape_with_browser()
        source = "browser"

    records = dedupe_records(records)
    save_csv(records)

    stats = ScrapeStats(source=source, records=len(records))
    print(f"Done. Source: {stats.source}. Records: {stats.records}. Output: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
