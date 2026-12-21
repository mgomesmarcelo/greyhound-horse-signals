"""Chrome (Selenium) para os scrapers de cavalos, com as configurações de src/horses/config.py."""
from selenium import webdriver

from src.core import selenium_driver
from src.horses.config import settings


def build_chrome_driver() -> webdriver.Chrome:
    return selenium_driver.build_chrome_driver(
        headless=settings.SELENIUM_HEADLESS,
        page_load_timeout=settings.SELENIUM_PAGELOAD_TIMEOUT_SEC,
    )
