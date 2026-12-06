import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

// o jsdom não tem estas APIs de navegador, usadas pelas primitivas do Radix
class ResizeObserverFalso {
  observe() {}
  unobserve() {}
  disconnect() {}
}
globalThis.ResizeObserver ??= ResizeObserverFalso as unknown as typeof ResizeObserver;
Element.prototype.scrollIntoView ??= function () {};
Element.prototype.hasPointerCapture ??= () => false;
Element.prototype.releasePointerCapture ??= function () {};
window.scrollTo = () => {};

afterEach(() => {
  cleanup();
  localStorage.clear();
  // volta o <html> ao estado inicial (tema e preferências de acessibilidade da 7.9)
  for (const k of Object.keys(document.documentElement.dataset)) delete document.documentElement.dataset[k];
  document.documentElement.dataset.tema = "escuro";
});
