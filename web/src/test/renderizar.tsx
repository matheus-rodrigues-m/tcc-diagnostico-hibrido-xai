import { render } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { ProvedorApp } from "../lib/contexto";
import { rotas } from "../rotas";

/** A aplicação inteira (barra, rotas, contexto) num endereço inicial, como no navegador. */
export function renderizarApp(endereco = "/") {
  const roteador = createMemoryRouter(rotas, { initialEntries: [endereco] });
  const r = render(
    <ProvedorApp>
      <RouterProvider router={roteador} />
    </ProvedorApp>,
  );
  return { ...r, roteador };
}
