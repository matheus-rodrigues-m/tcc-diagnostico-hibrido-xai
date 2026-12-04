import { Link } from "react-router";
import { CabecalhoPagina } from "../components/Pagina";

export function NaoEncontrada() {
  return (
    <div>
      <CabecalhoPagina titulo="Página não encontrada">
        Este endereço não existe na ferramenta. Escolha um destino no menu ou volte ao início.
      </CabecalhoPagina>
      <Link to="/" className="btn btn-primario">
        Voltar ao início
      </Link>
    </div>
  );
}
