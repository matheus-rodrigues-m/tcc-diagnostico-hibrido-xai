// Carimbo de origem da interface compilada (7.11, D7.37): SHA-256 das fontes que entram no
// `vite build`, gravado em dist/origem.json. O teste tests/test_web_dist.py refaz a conta e
// falha se a interface mudou e o dist/ versionado não foi recompilado. Quebras de linha são
// normalizadas (\r\n → \n) para o carimbo não depender do sistema que fez o checkout.
import { createHash } from "node:crypto";
import { readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const WEB = fileURLToPath(new URL("..", import.meta.url));
const FIXOS = ["index.html", "package-lock.json", "vite.config.ts", "tsconfig.app.json"];

export function fontes() {
  const lista = [...FIXOS];
  const andar = (dir) => {
    for (const nome of readdirSync(join(WEB, dir))) {
      const rel = `${dir}/${nome}`;
      if (statSync(join(WEB, rel)).isDirectory()) {
        if (rel !== "src/test") andar(rel);
      } else if (!/\.test\.tsx?$/.test(nome)) lista.push(rel);
    }
  };
  andar("src");
  andar("public");
  return lista.sort();
}

const h = createHash("sha256");
for (const f of fontes()) {
  h.update(f + "\n");
  h.update(readFileSync(join(WEB, f), "utf-8").replace(/\r\n/g, "\n"));
}
const origem = { sha256: h.digest("hex"), arquivos: fontes().length, gerador: "web/scripts/carimbo.mjs" };
writeFileSync(join(WEB, "dist", "origem.json"), JSON.stringify(origem, null, 1) + "\n");
console.log(`dist/origem.json: ${origem.arquivos} fontes, ${origem.sha256.slice(0, 16)}…`);
