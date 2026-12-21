"""Chrome (Selenium) para os scrapers de galgos, com as configurações de src/greyhounds/config.py."""
from selenium import webdriver

from src.core import selenium_driver
from src.greyhounds.config import settings


def build_chrome_driver() -> webdriver.Chrome:
    return selenium_driver.build_chrome_driver(
        headless=settings.SELENIUM_HEADLESS,
        page_load_timeout=settings.SELENIUM_PAGELOAD_TIMEOUT_SEC,
    )
