# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""HTML sources of the vision yardstick screenshots (all content invented for this set)."""

BASE = (
    "<html><head><meta charset='utf-8'><style>"
    "html{background:%(bg)s}body{margin:0;font-family:'DejaVu Sans',sans-serif;background:%(bg)s;color:%(fg)s}"
    "pre{margin:0;font-family:'DejaVu Sans Mono',monospace;font-size:%(fs)spx;line-height:1.45}"
    "%(css)s</style></head><body>%(body)s</body></html>"
)


def page(body, bg="#ffffff", fg="#1b1f24", fs=18, css=""):
    return BASE % {"bg": bg, "fg": fg, "fs": fs, "css": css, "body": body}


def ui_login():
    body = (
        "<div style='width:420px;margin:90px auto;padding:32px;border:1px solid #ccd;border-radius:10px'>"
        "<h2>Sign in to Hangar</h2><label>Email</label><br><input value='dev@example.org' "
        "style='width:100%;padding:8px;margin:6px 0 14px'><label>Password</label><br>"
        "<input type='password' value='xxxxxxxx' style='width:100%;padding:8px;border:2px solid #d32f2f'>"
        "<p style='color:#d32f2f'>Invalid password. 2 attempts left.</p>"
        "<button style='padding:10px 22px;background:#1565c0;color:#fff;border:0;border-radius:6px'>Sign in</button>"
        "</div>"
    )
    return page(body, bg="#f4f6fa"), (900, 520)


def ui_settings():
    def row(name, on):
        bg = "#2e7d32" if on else "#9e9e9e"
        x = "26px" if on else "2px"
        return (
            f"<div style='display:flex;justify-content:space-between;padding:16px 4px;border-bottom:1px solid #ddd'>"
            f"<span>{name}</span><span style='width:50px;height:26px;border-radius:13px;background:{bg};"
            f"position:relative;display:inline-block'><i style='position:absolute;top:2px;left:{x};width:22px;"
            f"height:22px;border-radius:11px;background:#fff'></i></span></div>"
        )

    body = (
        "<div style='width:560px;margin:40px auto'><h2>Preferences</h2>"
        + row("Dark mode", True)
        + row("Auto-save", True)
        + row("Notifications", False)
        + "</div>"
    )
    return page(body), (760, 380)


def ui_table():
    rows = [("Anna Roth", 37), ("Marta Klein", 148), ("Jonas Weber", 92), ("Lea Brandt", 64), ("Tim Vogel", 11)]
    trs = "".join(
        f"<tr><td>{n}</td><td>{n.split()[0].lower()}@example.org</td><td style='text-align:right'>{o}</td></tr>"
        for n, o in rows
    )
    css = "td,th{padding:10px 18px;border-bottom:1px solid #ddd;text-align:left}th{background:#eef}"
    body = (
        "<div style='margin:30px'><h3>Customers</h3><table style='border-collapse:collapse;width:700px'>"
        f"<tr><th>Name</th><th>Email</th><th>Orders</th></tr>{trs}</table></div>"
    )
    return page(body, css=css), (800, 420)


def ui_modal():
    body = (
        "<div style='background:#cfd8dc;height:100vh'><div style='width:520px;margin:0 auto;position:relative;"
        "top:120px;background:#fff;padding:28px;border-radius:10px;box-shadow:0 8px 30px #0006'>"
        "<h3>Delete project &lsquo;atlas-api&rsquo;?</h3><p>This removes 14 deployments and cannot be undone.</p>"
        "<div style='text-align:right'><button style='padding:10px 18px'>Cancel</button> "
        "<button style='padding:10px 18px;background:#c62828;color:#fff;border:0'>Delete forever</button></div>"
        "</div></div>"
    )
    return page(body), (800, 520)


def ui_dashboard():
    def card(t, v, c):
        return (
            f"<div style='flex:1;background:#fff;border-radius:10px;padding:20px;border-top:5px solid {c}'>"
            f"<div style='color:#666'>{t}</div><div style='font-size:46px;font-weight:bold'>{v}</div></div>"
        )

    body = (
        "<div style='padding:30px'><h2>Service overview</h2><div style='display:flex;gap:20px'>"
        + card("Requests (24h)", "1.2M", "#1565c0")
        + card("Errors (24h)", "317", "#c62828")
        + card("p95 latency", "184 ms", "#2e7d32")
        + "</div></div>"
    )
    return page(body, bg="#eceff1"), (1100, 300)


def ui_mobile():
    body = (
        "<div style='padding:20px'><h3>Your cart</h3>"
        "<div style='display:flex;justify-content:space-between;padding:10px 0'><span>Wool socks x2</span>"
        "<span>$24.00</span></div>"
        "<div style='display:flex;justify-content:space-between;padding:10px 0'><span>Rain jacket</span>"
        "<span>$52.50</span></div>"
        "<div style='display:flex;justify-content:space-between;padding:10px 0'><span>Shipping</span>"
        "<span>$8.00</span></div>"
        "<hr><div style='display:flex;justify-content:space-between;font-weight:bold;font-size:22px'>"
        "<span>Total</span><span>$84.50</span></div>"
        "<button style='width:100%;margin-top:30px;padding:16px;background:#ef6c00;color:#fff;"
        "border:0;border-radius:8px;"
        "font-size:18px'>Checkout</button></div>"
    )
    return page(body), (390, 700)


def code_page(code, title):
    body = (
        f"<div style='background:#1e1e1e;color:#d4d4d4;height:100vh;padding:24px'>"
        f"<div style='color:#888;margin-bottom:12px'>{title}</div><pre>{code}</pre></div>"
    )
    return page(body, bg="#1e1e1e", fs=20)


def code_python():
    code = (
        "import time\n\nMAX_RETRIES = 7\nBACKOFF_S = 0.5\n\n\ndef fetch(client, url):\n"
        "    for attempt in range(MAX_RETRIES):\n        try:\n            return client.get(url, timeout=3)\n"
        "        except TimeoutError:\n            time.sleep(BACKOFF_S * 2**attempt)\n    raise RuntimeError(url)\n"
    )
    return code_page(code, "client.py"), (900, 480)


def code_js():
    code = (
        "function total(items) {\n  let sum = 0;\n  for (let i = 0; i &lt;= items.length; i++) {\n"
        "    sum += items[i].price;\n  }\n  return sum;\n}\n"
    )
    return code_page(code, "cart.js"), (800, 330)


def code_css():
    code = (
        ".btn {\n  padding: 8px 16px;\n  border-radius: 4px;\n}\n\n.btn-primary {\n  background: #1e88e5;\n"
        "  color: #ffffff;\n}\n\n.btn-danger {\n  background: #e53935;\n}\n"
    )
    return code_page(code, "buttons.css"), (700, 520)


def code_rust():
    code = (
        "use std::collections::HashMap;\n\npub fn parse_header(line: &amp;str) -> Result&lt;(String, String), "
        "ParseError&gt; {\n"
        "    let (k, v) = line.split_once(':').ok_or(ParseError::NoColon)?;\n"
        "    Ok((k.trim().to_lowercase(), v.trim().to_string()))\n}\n"
    )
    return code_page(code, "src/http.rs"), (1100, 330)


def term_page(text, title):
    body = (
        f"<div style='background:#0c0c0c;color:#cccccc;height:100vh;padding:20px'>"
        f"<div style='color:#6a9955;margin-bottom:8px'>{title}</div><pre>{text}</pre></div>"
    )
    return page(body, bg="#0c0c0c", fs=18)


def term_pytest():
    t = (
        "$ pytest -q\n..........F....F..........................F......\n"
        "================= short test summary info =================\n"
        "FAILED tests/test_cart.py::test_discount_rounding - AssertionError: assert 19.99 == 20.0\n"
        "FAILED tests/test_cart.py::test_empty_cart - KeyError: 'items'\n"
        "FAILED tests/test_api.py::test_timeout - TimeoutError\n"
        "============== 3 failed, 41 passed in 4.12s ==============\n"
    )
    return term_page(t, "bash"), (1100, 260)


def term_rustc():
    t = (
        "error[E0382]: borrow of moved value: `config`\n  --&gt; src/main.rs:27:20\n   |\n"
        "21 |     let config = Config::load()?;\n   |         ------ move occurs because `config` has type `Config`\n"
        "25 |     let server = Server::new(config);\n   |                              ------ value moved here\n"
        '27 |     println!("{}", config.port);\n   |                    ^^^^^^^^^^^ value borrowed here after move\n'
    )
    return term_page(t, "cargo build"), (1000, 330)


def term_gitlog():
    t = (
        "$ git log --oneline -6\n9d41be7 docs: update install notes\nc07a1f5 feat: add retry budget\n"
        "a3f9c21 fix: handle empty cart\n5be8d30 refactor: split router\n71c2e94 test: cover discount rounding\n"
        "e0b6a18 chore: bump deps\n"
    )
    return term_page(t, "git"), (800, 290)


def term_docker():
    t = (
        "$ docker ps\nCONTAINER ID  IMAGE          STATUS        PORTS                   NAMES\n"
        "3f1a9c2d7e10  nginx:1.27     Up 2 hours    0.0.0.0:8080-&gt;80/tcp   web-front\n"
        "b72e0d44a9c1  postgres:16    Up 2 hours    0.0.0.0:5432-&gt;5432/tcp pg-main\n"
        "19cc5f8a3b66  redis:7        Up 2 hours    0.0.0.0:6379-&gt;6379/tcp cache\n"
    )
    return term_page(t, "bash"), (1100, 220)


def web_pricing():
    def plan(n, p, extra="", hl=False):
        b = "3px solid #1565c0" if hl else "1px solid #ccc"
        return (
            f"<div style='flex:1;border:{b};border-radius:12px;padding:24px;text-align:center;background:#fff'>"
            f"{extra}<h3>{n}</h3><div style='font-size:40px'>{p}</div><div>per month</div></div>"
        )

    badge = "<div style='color:#1565c0;font-weight:bold'>Most popular</div>"
    body = (
        "<div style='padding:40px'><h1 style='text-align:center'>Choose your plan</h1>"
        "<div style='display:flex;gap:24px;width:900px;margin:30px auto'>"
        + plan("Free", "$0")
        + plan("Pro", "$19", badge, True)
        + plan("Team", "$49")
        + "</div></div>"
    )
    return page(body, bg="#f5f7fa"), (1000, 420)


def web_landing():
    nav = "".join(f"<span style='margin:0 18px'>{x}</span>" for x in ["Home", "Docs", "Pricing", "Blog", "Contact"])
    body = (
        f"<div style='background:#0d47a1;color:#fff;padding:22px 40px;font-size:22px'>"
        f"<b>Acme Cloud</b><span style='float:right'>{nav}</span></div>"
        "<div style='padding:140px 80px'><h1 style='font-size:72px;margin:0'>Ship faster.</h1>"
        "<p style='font-size:28px;color:#455a64'>Deploy in seconds, scale without limits.</p>"
        "<button style='font-size:26px;padding:18px 40px;background:#ff6f00;color:#fff;border:0;border-radius:8px'>"
        "Start free trial</button></div>"
    )
    return page(body, bg="#fafafa"), (1920, 1080)


HTML_PAGES = {
    "ui-login-error": ui_login,
    "ui-settings-toggles": ui_settings,
    "ui-table-orders": ui_table,
    "ui-delete-dialog": ui_modal,
    "ui-dashboard-cards": ui_dashboard,
    "ui-mobile-cart": ui_mobile,
    "code-python-retries": code_python,
    "code-js-off-by-one": code_js,
    "code-css-colors": code_css,
    "code-rust-function": code_rust,
    "term-pytest-summary": term_pytest,
    "term-rustc-error": term_rustc,
    "term-git-log": term_gitlog,
    "term-docker-ps": term_docker,
    "web-pricing": web_pricing,
    "web-landing-nav": web_landing,
}
