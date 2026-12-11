/* Applies the saved theme before first paint (loaded synchronously in <head>). */
(function () {
  try {
    var t = localStorage.getItem("careloop.theme");
    if (t === "light" || t === "dark") document.documentElement.setAttribute("data-theme", t);
  } catch (e) { /* storage unavailable: follow the system theme */ }
})();

/* Optional web fonts: added after load so a blocked or offline font host never delays first paint.
   The CSS font stacks fall back to system fonts, so nothing depends on this. */
(function () {
  window.addEventListener("load", function () {
    if (navigator.onLine === false) return;
    var link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = "https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible+Next:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap";
    document.head.appendChild(link);
  });
})();
