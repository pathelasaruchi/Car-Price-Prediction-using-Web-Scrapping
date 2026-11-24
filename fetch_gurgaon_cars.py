"""Collect Gurgaon car cards that Cars24 exposes while scrolling its listings page."""

import re
from pathlib import Path

import pandas as pd
from playwright.sync_api import Page, sync_playwright


PAGE_URL = "https://www.cars24.com/buy-used-cars-gurgaon/"
CAR_CARD_SELECTOR = 'a[class*="carCardWrapper"]'
SCROLL_STEP_PIXELS = 650
SCROLL_WAIT_MS = 500
NO_GROWTH_AT_BOTTOM_LIMIT = 12
MAX_SCROLL_STEPS = 500
SOURCE_PREFIX = re.compile(
    r"^(?:BOOKED\s+)?(?:Cars24 Owned Stock|Verified Direct Seller)\s+",
    flags=re.IGNORECASE,
)
YEAR_PATTERN = re.compile(r"-(\d{4})-cars-gurgaon-", flags=re.IGNORECASE)
KM_PATTERN = re.compile(r"([\d,]+)\s*km\b", flags=re.IGNORECASE)
FUEL_TRANSMISSION_PATTERN = re.compile(
    r"\b(Petrol|Diesel|CNG|Electric|Hybrid|LPG)\s+(Manual|Auto)\b",
    flags=re.IGNORECASE,
)
PRICE_PATTERN = re.compile(
    r"₹\s*([\d,]+(?:\.\d+)?)\s*(lakh|lac|L|K)?\b",
    flags=re.IGNORECASE,
)


def read_main_cards(page: Page) -> list[dict[str, str]]:
    """Read currently loaded Gurgaon cards from the browser, excluding nearby recommendations."""
    # Read the live DOM so each scroll only processes card elements, not the entire page HTML.
    return page.locator(CAR_CARD_SELECTOR).evaluate_all(
        """cards => cards
            .filter(card => !card.closest('[class*="nearbyListingWrapper"]'))
            .map(card => ({
                name: card.innerText.replace(/\\s+/g, " ").trim(),
                url: card.href
            }))
            .filter(card => card.url && card.name)
        """
    )


def read_advertised_total(page: Page) -> int | None:
    """Read the total Gurgaon inventory count displayed in the page title or text."""
    # Prefer the title because it is short and avoids repeatedly parsing the full page body.
    page_text = page.title()
    total_match = re.search(
        r"([\d,]+)\s+Second Hand Cars",
        page_text,
        flags=re.IGNORECASE,
    )
    if total_match:
        return int(total_match.group(1).replace(",", ""))

    # Fall back to the body if the title does not contain the inventory count.
    page_text = page.locator("body").inner_text()
    total_match = re.search(
        r"([\d,]+)\s+Second Hand Cars in Gurgaon",
        page_text,
        flags=re.IGNORECASE,
    )
    return int(total_match.group(1).replace(",", "")) if total_match else None


def structure_car(car: dict[str, str]) -> dict[str, str | int]:
    """Convert a listing card into numeric and categorical regression-model fields."""
    name = car["name"]
    url = car["url"]

    year_match = YEAR_PATTERN.search(url)
    km_match = KM_PATTERN.search(name)
    fuel_transmission_match = FUEL_TRANSMISSION_PATTERN.search(name)
    price_matches = list(PRICE_PATTERN.finditer(name))
    if not year_match or not km_match or not fuel_transmission_match or not price_matches:
        raise ValueError(f"Could not parse required listing fields from: {name}")

    year = int(year_match.group(1))
    title = SOURCE_PREFIX.sub("", name, count=1)
    title = re.sub(rf"^{year}\s+", "", title, count=1)
    title_km_match = KM_PATTERN.search(title)
    if not title_km_match:
        raise ValueError(f"Could not isolate vehicle variant from: {name}")
    variant = title[: title_km_match.start()].strip()
    if not variant:
        raise ValueError(f"Could not parse vehicle variant from: {name}")

    # The last listed price is the sale price; convert the lakh display to rupees.
    price_match = price_matches[-1]
    price_value = float(price_match.group(1).replace(",", ""))
    price_unit = (price_match.group(2) or "").lower()
    if price_unit in {"lakh", "lac", "l"}:
        price_rupees = int(round(price_value * 100_000))
    elif price_unit == "k":
        price_rupees = int(round(price_value * 1_000))
    else:
        price_rupees = int(round(price_value))

    fuel_type, transmission = fuel_transmission_match.groups()
    return {
        "car_name": variant,
        "year": year,
        "km_driven": int(km_match.group(1).replace(",", "")),
        "fuel_type": fuel_type.title(),
        "transmission": "Automatic" if transmission.lower() == "auto" else "Manual",
        "city": "Gurgaon",
        "price": price_rupees,
        # Preserve the source URL so each transformed row remains traceable.
        "url": url,
    }


def fetch_gurgaon_cars() -> tuple[list[dict[str, str]], int | None]:
    """Open Cars24 in Chromium, scroll for more cards, and return the collected results."""
    cars_by_url: dict[str, dict[str, str]] = {}
    advertised_total = None
    no_growth_at_bottom = 0
    last_progress_count = 0

    # Launch a real browser so the site's JavaScript can run.
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            response = page.goto(
                PAGE_URL,
                wait_until="domcontentloaded",
                timeout=60_000,
            )
            if response is None or response.status >= 400:
                status = response.status if response else "no response"
                raise RuntimeError(f"Could not open Cars24 page: {status}")

            # Wait for the first batch of car cards to appear before scraping.
            page.locator(CAR_CARD_SELECTOR).first.wait_for(
                state="attached",
                timeout=30_000,
            )
            advertised_total = read_advertised_total(page)

            # Repeatedly scroll and collect cards until the page stops adding results.
            for _ in range(MAX_SCROLL_STEPS):
                current_cars = read_main_cards(page)
                cars_by_url.update({car["url"]: car for car in current_cars})
                if len(cars_by_url) // 100 > last_progress_count // 100:
                    total_text = advertised_total or "unknown"
                    print(
                        f"Loaded {len(cars_by_url)} of {total_text} advertised cars...",
                        flush=True,
                    )
                    last_progress_count = len(cars_by_url)

                if advertised_total is not None and len(cars_by_url) >= advertised_total:
                    break

                # Scroll in small steps; jumping straight to the bottom can skip lazy-load triggers.
                previous_car_count = len(cars_by_url)
                page.mouse.wheel(0, SCROLL_STEP_PIXELS)
                page.wait_for_timeout(SCROLL_WAIT_MS)

                # Check whether this step exposed more main Gurgaon listings.
                current_cars = read_main_cards(page)
                cars_by_url.update({car["url"]: car for car in current_cars})

                at_page_bottom = page.evaluate(
                    "window.scrollY + window.innerHeight >= "
                    "document.documentElement.scrollHeight - 20"
                )
                if len(cars_by_url) > previous_car_count:
                    no_growth_at_bottom = 0
                elif at_page_bottom:
                    no_growth_at_bottom += 1
                else:
                    no_growth_at_bottom = 0

                # Stop only when the page is at its bottom and repeated scrolling adds no cars.
                if no_growth_at_bottom >= NO_GROWTH_AT_BOTTOM_LIMIT:
                    break

            # Include any cards that appeared during the final scroll.
            final_cars = read_main_cards(page)
            cars_by_url.update({car["url"]: car for car in final_cars})
        finally:
            browser.close()

    return list(cars_by_url.values()), advertised_total


def save_cars(cars: list[dict[str, str]], complete: bool) -> Path:
    """Write structured cars to CSV, marking the file partial if fewer than the page total were found."""
    filename = "gurgaon_cars.csv" if complete else "gurgaon_cars_partial.csv"
    output_path = Path(__file__).with_name(filename)
    fieldnames = [
        "car_name",
        "year",
        "km_driven",
        "fuel_type",
        "transmission",
        "city",
        "price",
        "url",
    ]

    # Owner count is omitted: the listing cards do not show 1st/2nd-owner information.
    cars_dataframe = pd.DataFrame(
        [structure_car(car) for car in cars],
        columns=fieldnames,
    )
    cars_dataframe.to_csv(output_path, index=False)

    return output_path


def main() -> None:
    """Run the scrape, save its results, and report whether the site exposed all cars."""
    cars, advertised_total = fetch_gurgaon_cars()
    complete = advertised_total is not None and len(cars) >= advertised_total
    output_path = save_cars(cars, complete)

    print(f"Gurgaon car cards collected: {len(cars)}")
    if advertised_total is not None:
        print(f"Cars advertised on the page: {advertised_total}")
    print(f"Saved to: {output_path}")

    if not complete:
        print(
            "INCOMPLETE: scrolling stopped before all advertised cars were found. "
            "This page may only expose a first batch; check its pagination or "
            "listing-data source instead of treating this CSV as the full inventory."
        )


if __name__ == "__main__":
    main()
