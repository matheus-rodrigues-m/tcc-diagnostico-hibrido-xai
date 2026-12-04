import { createContext, useContext } from "react";
import type { Conteudo, Status } from "./types";

export interface ContextoApp {
  status: Status | null;
  semServidor: boolean;
  conteudo: Conteudo | null;
}

export const Ctx = createContext<ContextoApp>({ status: null, semServidor: false, conteudo: null });

export const useApp = () => useContext(Ctx);
