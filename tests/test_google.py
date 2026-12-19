import re
from playwright.sync_api import Page, expect


def test_google(page: Page):
    page.goto("https://www.google.com")

    # Use regex pattern instead of lambda function
    expect(page).to_have_title(re.compile(r".*Google.*"))