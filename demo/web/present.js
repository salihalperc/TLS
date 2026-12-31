// /present: slide navigation. The demo iframe is loaded once and only hidden/shown, so its WebSocket stays open.
"use strict";

const slides = [...document.querySelectorAll(".slide")];
const counter = document.getElementById("counter");
const frame = document.getElementById("demo");
const FIELDS = "input, select, textarea, [contenteditable]";
const IDLE_MS = 2000;
let current = 0;
let idleTimer = null;

function show(i) {
  current = Math.max(0, Math.min(slides.length - 1, i));
  slides.forEach((s, k) => s.classList.toggle("active", k === current));
  counter.textContent = `${current + 1} / ${slides.length}`;
}

function go(i) {
  frame.contentDocument?.activeElement?.blur();      // no demo control keeps the focus on another slide
  window.focus();
  show(i);
}

// ---------------------------------------------------------------- counter
const isFullscreen = () => !!document.fullscreenElement || matchMedia("(display-mode: fullscreen)").matches;

function wake() {
  counter.classList.remove("idle");
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => counter.classList.toggle("idle", isFullscreen()), IDLE_MS);
}

function toggleFullscreen() {
  const p = document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  p.catch((e) => console.warn("fullscreen:", e.message));
}

// ---------------------------------------------------------------- keys (this window and the iframe's window)
const KEYS = {
  ArrowRight: () => go(current + 1), " ": () => go(current + 1), PageDown: () => go(current + 1),
  ArrowLeft: () => go(current - 1), PageUp: () => go(current - 1),
  Home: () => go(0), End: () => go(slides.length - 1),
  f: toggleFullscreen, F: toggleFullscreen,
};
const inField = (e) => !!e.target.closest?.(FIELDS);

function onKeyDown(e) {
  if (e.ctrlKey || e.metaKey || e.altKey || inField(e) || !Object.hasOwn(KEYS, e.key)) return;
  e.preventDefault();                                // Space on a focused mode button must not press it again
  if (!e.repeat) KEYS[e.key]();
}

function onKeyUp(e) {                                // some browsers press a button on keyup
  if (e.key === " " && !inField(e)) e.preventDefault();
}

function listen(win) {
  win.addEventListener("keydown", onKeyDown, true);
  win.addEventListener("keyup", onKeyUp, true);
  win.addEventListener("mousemove", wake, { passive: true });
}

// After a mouse change the τ slider / speed menu gives the focus back, so the next key changes the slide.
// After a keyboard change it keeps the focus.
function releaseFields(win) {
  let mouse = false;
  win.addEventListener("pointerdown", () => { mouse = true; }, true);
  win.addEventListener("keydown", () => { mouse = false; }, true);
  win.addEventListener("change", (e) => { if (mouse && inField(e)) e.target.blur(); });
  win.addEventListener("click", (e) => {             // slider clicked without changing its value
    if (mouse && e.target.matches?.("input[type=range]")) e.target.blur();
  });
}

listen(window);
document.addEventListener("fullscreenchange", wake);
frame.addEventListener("load", () => { listen(frame.contentWindow); releaseFields(frame.contentWindow); });
frame.src = "/?theme=light";                                     // set here, after the load listener; never changed again
show(0);
wake();
