"""Exercise both saved models before publishing the web image."""
from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py", default_timeout=60).run()
assert not app.exception, app.exception
app.checkbox[2].check().run()
app.button[0].click().run()
assert not app.exception, app.exception
for label in ("New restaurant estimate", "Established restaurant estimate"):
    assert any(label in item.value for item in app.markdown), label
