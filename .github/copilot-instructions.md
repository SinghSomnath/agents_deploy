# Playwright Automation Rules

This repository uses Python Playwright only.

Rules:

1. All browser automation must be written in Python.
2. Use pytest as the test runner.
3. Use pytest-playwright fixtures.
4. Never create JavaScript or TypeScript Playwright tests.
5. Use Playwright sync API unless explicitly requested otherwise.
6. Prefer get_by_role(), get_by_label(), get_by_text(), and get_by_placeholder().
7. Avoid brittle CSS/XPath selectors unless necessary.
8. Do not use page.wait_for_timeout() for synchronization.
9. Use Playwright web-first assertions where applicable.
10. Keep test files under tests/.
11. Use Page Object Model for reusable application pages.
12. Keep reusable page classes under pages/.
13. Never hard-code passwords, OTPs, API keys, or other secrets.
14. Use environment variables for credentials.