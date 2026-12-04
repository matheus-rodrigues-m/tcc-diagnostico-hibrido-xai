import type { RouteObject } from "react-router";
import { Layout } from "./components/Layout";
import { Inicio } from "./pages/Inicio";
import { NaoEncontrada } from "./pages/NaoEncontrada";
import { RaioX } from "./pages/RaioX";
import { RiscoCardiaco } from "./pages/RiscoCardiaco";

// A página de modelos (com o leitor de markdown das fichas) só é baixada quando aberta.
export const rotas: RouteObject[] = [
  {
    element: <Layout />,
    // primeira carga direto numa rota sob demanda (por exemplo, /modelos)
    hydrateFallbackElement: <p className="p-6 text-texto-secundario">Carregando…</p>,
    children: [
      { index: true, element: <Inicio /> },
      { path: "raio-x", element: <RaioX /> },
      { path: "risco-cardiaco", element: <RiscoCardiaco /> },
      { path: "modelos", lazy: () => import("./pages/Modelos").then((m) => ({ Component: m.Modelos })) },
      { path: "*", element: <NaoEncontrada /> },
    ],
  },
];
