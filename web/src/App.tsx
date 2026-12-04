import { createBrowserRouter, RouterProvider } from "react-router";
import { ProvedorApp } from "./lib/contexto";
import { rotas } from "./rotas";

const roteador = createBrowserRouter(rotas);

export function App() {
  return (
    <ProvedorApp>
      <RouterProvider router={roteador} />
    </ProvedorApp>
  );
}
