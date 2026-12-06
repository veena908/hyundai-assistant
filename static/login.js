(() => {
  const $ = (id) => document.getElementById(id);
  const EMAIL_RE = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;
  let mode = "login";
  let signupOpen = false;

  const COPY = {
    login: { title: "Welcome back", sub: "Sign in to continue to your workspace.",
             switchText: "Don't have an account?", switchBtn: "Create one" },
    register: { title: "Create your account", sub: "Get access to the Hyundai brochure assistant in under a minute.",
                switchText: "Already have an account?", switchBtn: "Sign in" },
  };

  // ------------------------------------------------------------ helpers
  function setFieldError(id, msg) {
    const input = $(id), err = $(`${id}-err`);
    if (err) err.textContent = msg || "";
    if (input) {
      input.classList.toggle("invalid", !!msg);
      input.setAttribute("aria-invalid", msg ? "true" : "false");
    }
  }
  function clearErrors() {
    document.querySelectorAll(".field-error").forEach((e) => (e.textContent = ""));
    document.querySelectorAll("input.invalid").forEach((i) => i.classList.remove("invalid"));
    showAlert("");
  }
  function showAlert(msg) {
    $("form-alert").classList.toggle("hidden", !msg);
    $("form-alert-text").textContent = msg || "";
  }
  function setBusy(btn, busy) {
    btn.disabled = busy;
    btn.classList.toggle("busy", busy);
  }

  function setMode(next, { focus = true } = {}) {
    mode = next === "register" && signupOpen ? "register" : "login";
    const c = COPY[mode];
    $("auth-title").textContent = c.title;
    $("auth-sub").textContent = c.sub;
    $("switch-text").textContent = c.switchText;
    $("switch-btn").textContent = c.switchBtn;
    $("login-form").classList.toggle("hidden", mode !== "login");
    $("register-form").classList.toggle("hidden", mode !== "register");
    document.querySelectorAll("#mode-tabs button").forEach((b) => {
      const on = b.dataset.mode === mode;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.title = `${mode === "login" ? "Sign in" : "Create account"} · Hyundai Automotive Assistant`;
    history.replaceState(null, "", mode === "register" ? "#signup" : location.pathname);
    clearErrors();
    if (focus) (mode === "login" ? $("login-email") : $("reg-name")).focus();
  }

  // ------------------------------------------------------------ show / hide password
  const EYE = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>';
  const EYE_OFF = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 3l18 18M10.6 5.1A10 10 0 0 1 12 5c6.4 0 10 7 10 7a17 17 0 0 1-3.2 4.1M6.6 6.6A17 17 0 0 0 2 12s3.6 7 10 7a9.8 9.8 0 0 0 5.4-1.6M9.9 9.9a3 3 0 0 0 4.2 4.2"/></svg>';
  document.querySelectorAll(".eye").forEach((btn) => {
    btn.innerHTML = EYE;
    btn.addEventListener("click", () => {
      const input = $(btn.dataset.target);
      const show = input.type === "password";
      input.type = show ? "text" : "password";
      btn.innerHTML = show ? EYE_OFF : EYE;
      btn.setAttribute("aria-label", show ? "Hide password" : "Show password");
    });
  });

  // ------------------------------------------------------------ password strength
  function strength(pw) {
    let s = 0;
    if (pw.length >= 8) s++;
    if (pw.length >= 12) s++;
    if (/[A-Za-z]/.test(pw) && /\d/.test(pw)) s++;
    if (/[^A-Za-z0-9]/.test(pw) || (/[a-z]/.test(pw) && /[A-Z]/.test(pw))) s++;
    return pw ? Math.max(1, s) : 0;
  }
  const LABELS = ["", "Weak", "Fair", "Good", "Strong"];
  function updatePasswordUi() {
    const pw = $("reg-password").value;
    const s = strength(pw);
    $("strength").className = `strength s${s}`;
    $("strength-label").textContent = LABELS[s];
    $("req-len").classList.toggle("met", pw.length >= 8);
    $("req-mix").classList.toggle("met", /[A-Za-z]/.test(pw) && /\d/.test(pw));
    const confirm = $("reg-confirm").value;
    if (confirm) setFieldError("reg-confirm", confirm === pw ? "" : "Passwords don't match.");
  }
  $("reg-password").addEventListener("input", updatePasswordUi);
  $("reg-confirm").addEventListener("input", updatePasswordUi);

  // ------------------------------------------------------------ validation
  function validateLogin() {
    let ok = true;
    const email = $("login-email").value.trim();
    if (!EMAIL_RE.test(email)) { setFieldError("login-email", "Enter a valid email address."); ok = false; }
    if (!$("login-password").value) { setFieldError("login-password", "Enter your password."); ok = false; }
    return ok;
  }
  function validateRegister() {
    let ok = true;
    const name = $("reg-name").value.trim();
    const email = $("reg-email").value.trim();
    const pw = $("reg-password").value;
    if (name.length < 2) { setFieldError("reg-name", "Enter your full name."); ok = false; }
    if (!EMAIL_RE.test(email)) { setFieldError("reg-email", "Enter a valid email address."); ok = false; }
    if (pw.length < 8 || !/[A-Za-z]/.test(pw) || !/\d/.test(pw)) {
      $("req-len").classList.toggle("unmet", pw.length < 8);
      $("req-mix").classList.toggle("unmet", !(/[A-Za-z]/.test(pw) && /\d/.test(pw)));
      ok = false;
    }
    if ($("reg-confirm").value !== pw) { setFieldError("reg-confirm", "Passwords don't match."); ok = false; }
    return ok;
  }
  document.querySelectorAll("input").forEach((i) => i.addEventListener("input", () => {
    if (i.classList.contains("invalid") && i.id !== "reg-confirm") setFieldError(i.id, "");
    document.querySelectorAll(".checklist .unmet").forEach((li) => li.classList.remove("unmet"));
  }));

  // ------------------------------------------------------------ submit
  async function submit(path, body, btn) {
    setBusy(btn, true);
    showAlert("");
    try {
      const res = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (res.ok) { btn.querySelector(".btn-label").textContent = "Success, redirecting…"; window.location.href = "/"; return; }
      const data = await res.json().catch(() => ({}));
      const msg = typeof data.detail === "string" ? data.detail : "Something went wrong. Please try again.";
      // route server messages to the matching field where possible
      if (mode === "register" && /name/i.test(msg)) setFieldError("reg-name", msg);
      else if (mode === "register" && /already exists/i.test(msg)) setFieldError("reg-email", msg);
      else if (mode === "register" && /email/i.test(msg)) setFieldError("reg-email", msg);
      else showAlert(msg);
      setBusy(btn, false);
    } catch {
      showAlert("Can't reach the server. Check your connection and try again.");
      setBusy(btn, false);
    }
  }

  $("login-form").addEventListener("submit", (e) => {
    e.preventDefault();
    clearErrors();
    if (!validateLogin()) return;
    submit("/api/auth/login", { email: $("login-email").value.trim(), password: $("login-password").value }, $("login-submit"));
  });
  $("register-form").addEventListener("submit", (e) => {
    e.preventDefault();
    clearErrors();
    if (!validateRegister()) return;
    submit("/api/auth/register", {
      full_name: $("reg-name").value.trim(),
      email: $("reg-email").value.trim(),
      password: $("reg-password").value,
    }, $("register-submit"));
  });

  document.querySelectorAll("#mode-tabs button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $("switch-btn").addEventListener("click", () => setMode(mode === "login" ? "register" : "login"));

  // ------------------------------------------------------------ init
  fetch("/api/auth/config").then((r) => r.json()).then((cfg) => {
    signupOpen = !!cfg.signup_open;
    $("mode-tabs").classList.toggle("hidden", !signupOpen);
    $("switch-line").classList.toggle("hidden", !signupOpen);
    setMode(location.hash === "#signup" ? "register" : "login", { focus: false });
  }).catch(() => setMode("login", { focus: false }));
})();
