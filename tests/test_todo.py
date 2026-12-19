from playwright.sync_api import Page, expect


def test_add_and_verify_todos(page: Page):
    page.goto("https://demo.playwright.dev/todomvc")

    expect(page).to_have_title("React • TodoMVC")

    todo_input = page.get_by_role("textbox", name="What needs to be done?")
    todos = [
        "Learn Playwright MCP",
        "Build AI test automation",
        "Run tests from VS Code",
    ]

    for todo in todos:
        todo_input.fill(todo)
        todo_input.press("Enter")

    todo_items = page.get_by_role("listitem").filter(
        has=page.get_by_role("checkbox", name="Toggle Todo")
    )
    expect(todo_items).to_have_count(3)
    expect(todo_items).to_contain_text(todos)
