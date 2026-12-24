from types import SimpleNamespace
from unittest.mock import patch

from app.services import data_service


def _make_response(status_code: int, text: str = "", json_data=None):
    return SimpleNamespace(
        status_code=status_code,
        content=text.encode("utf-8"),
        text=text,
        json=lambda: json_data or {},
    )


def test_stock_classification_covers_nifty50_without_unknown():
    assert len(data_service.STOCK_CLASSIFICATION) >= 49
    for ticker, (sector, industry) in data_service.STOCK_CLASSIFICATION.items():
        assert sector and sector != "Unknown", f"{ticker} missing sector"
        assert industry and industry != "Unknown", f"{ticker} missing industry"
    assert data_service.SCREENER_SLUG_MAP["MM"] == "M%26M"
    assert data_service.SCREENER_SLUG_MAP["TATAMOTORS"] == "TMCV"


def test_get_stock_fundamentals_parses_live_screener_sector_and_industry():
    screener_html = """
    <section id="peers">
      <p class="sub">
        <a href="/market/IN01/">New Sector</a> &gt;
        <a href="/market/IN01/IND/">Specific Industry</a>
      </p>
    </section>
    <ul id="top-ratios">
      <li><span class="name">Market Cap</span><span class="nowrap">₹ 1,000 Cr.</span></li>
      <li><span class="name">Stock P/E</span><span class="nowrap">18.5</span></li>
      <li><span class="name">Dividend Yield</span><span class="nowrap">1.2 %</span></li>
    </ul>
    """
    chart_json = {
        "chart": {
            "result": [
                {
                    "meta": {"regularMarketPrice": 500.0, "chartPreviousClose": 495.0, "regularMarketVolume": 1000},
                    "indicators": {"quote": [{"close": [495.0, 500.0], "volume": [900, 1000]}]},
                }
            ]
        }
    }

    fake_session = SimpleNamespace(get=lambda url, timeout=7: _make_response(200, text=screener_html))
    with (
        patch("app.services.data_service.requests.get", return_value=_make_response(200, json_data=chart_json)),
        patch("app.services.data_service.yf_session", fake_session),
    ):
        res = data_service.get_stock_fundamentals("NEWCUSTOM")

    assert res["sector"] == "New Sector"
    assert res["industry"] == "Specific Industry"
    assert res["pe_ratio"] == 18.5
    assert res["dividend_yield"] == 1.2
    assert res["market_cap"] == 10_000_000_000.0


def test_get_stock_fundamentals_uses_classification_fallback_when_screener_fails():
    chart_json = {
        "chart": {
            "result": [
                {
                    "meta": {"regularMarketPrice": 291.8, "chartPreviousClose": 307.1, "regularMarketVolume": 3693711},
                    "indicators": {"quote": [{"close": [307.1, 291.8], "volume": [5000000, 3693711]}]},
                }
            ]
        }
    }
    fake_session = SimpleNamespace(get=lambda url, timeout=7: _make_response(503, text=""))
    with (
        patch("app.services.data_service.requests.get", return_value=_make_response(200, json_data=chart_json)),
        patch("app.services.data_service.yf_session", fake_session),
    ):
        res = data_service.get_stock_fundamentals("BPCL")

    assert res["sector"] == "Petroleum Products"
    assert res["industry"] == "Refineries & Marketing"
