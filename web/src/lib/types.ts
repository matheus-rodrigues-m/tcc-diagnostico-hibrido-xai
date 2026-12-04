// Tipos das respostas da API local (src/tcc_diag/web/api.py), conferidos nas respostas reais.

export type EstadoModelo = "carregando" | "pronto" | "indisponivel";

export interface Status {
  versao: string;
  modelos: { raio_x: EstadoModelo; cardiaco: EstadoModelo };
  erros: Partial<Record<"raio_x" | "cardiaco", string>>;
  dispositivo: "GPU" | "CPU" | null;
  integridade_ok: boolean;
  problemas_integridade: string[];
}

export interface Conteudo {
  aviso: string;
  gradcam_legenda: string;
  gradcam_nulo: string;
  zonas: Record<Zona, string>;
  explicacao_contribuicoes: string;
  saidas_raio_x: Record<ModuloRaioX, { positivo: string; negativo: string }>;
}

export interface Alerta {
  chave: string | null;
  nivel: "alerta" | "atencao";
  titulo: string;
  texto: string;
}

// ---------------------------------------------------------------- cardíaco

export interface Opcao {
  valor: number;
  rotulo: string;
}

interface CampoBase {
  campo: string;
  grupo: string;
  rotulo: string;
  unidade: string;
  ajuda: string;
  opcional: boolean;
}

export interface CampoNumero extends CampoBase {
  tipo: "numero";
  min: number;
  max: number;
  treino: [number, number];
  passo: number;
}

export interface CampoOpcoes extends CampoBase {
  tipo: "opcoes";
  opcoes: Opcao[];
}

export type Campo = CampoNumero | CampoOpcoes;

export interface Campos {
  grupos: string[];
  campos: Campo[];
}

export type Zona = "baixo risco" | "indeterminado" | "alto risco";

export interface Contribuicao {
  feature: string;
  label: string;
  value: string;
  logodds: number;
  direction: "aumenta" | "diminui";
}

export interface ResultadoCardiaco {
  model: "completo" | "reduzido";
  probability: number;
  zone: Zona;
  zone_text: string;
  t_low: number;
  t_high: number;
  top3: Contribuicao[];
  contributions: Contribuicao[];
  base_logodds: number;
  warnings: string[];
  alertas: Alerta[];
  explanation_caption: string;
  notes: Record<string, string>;
  disclaimer: string;
  artifact_sha256: string;
}

export type DadosCardiacos = Record<string, number | null>;

// ---------------------------------------------------------------- raio-X

export type ModuloRaioX = "pediatrico" | "adulto";

export interface PreviaArquivo {
  formato: "dicom" | "imagem" | string;
  largura: number;
  altura: number;
  idade_dicom: number | null;
  imagem: string;
}

/** Domínio de aplicabilidade (7.8b): a radiografia se parece com as do treino do módulo? */
export interface DominioRaioX {
  inside: boolean;
  score: number;
  threshold: number;
  /** fração da validação com escore menor ou igual (0–1) */
  percentile: number;
  /** true: fora do domínio, o resultado é inconclusivo (D7.29) */
  decides: boolean;
}

export interface ResultadoRaioX {
  module: ModuloRaioX;
  status: "positivo" | "negativo" | "inconclusivo";
  /** leitura da rede (margem ≥ limiar), mesmo quando o status é inconclusivo */
  positive: boolean;
  output_text: string;
  /** leitura da rede em palavras; secundária quando o resultado é inconclusivo */
  network_text: string;
  domain: DominioRaioX;
  probability: number;
  margin: number;
  seed_margins: number[];
  agreement: boolean;
  gradcam: { mass: number[][] | null; null_seeds: number; legend: string };
  warnings: string[];
  alertas: Alerta[];
  notes: string[];
  image_info: {
    formato: string;
    leitor?: string;
    altura: number;
    largura: number;
    proporcao: number;
    dicom: Record<string, string | number | null>;
  };
  disclaimer: string;
  imagem: string;
  mapa: string | null;
  limiar_probabilidade: number;
}

// ---------------------------------------------------------------- modelos e exemplos

export interface Modulo {
  id: "raiox_pediatrico" | "raiox_adulto" | "cardiaco_completo" | "cardiaco_reduzido";
  tipo: "raio-x" | "cardiaco";
  titulo: string;
  para_quem: string;
  uso: string;
  desempenho: {
    conjunto: string;
    auc: number;
    sensibilidade: number | null;
    especificidade: number | null;
  };
  limites: string[];
  nao_usar: string[];
}

export interface Modelos {
  modulos: Modulo[];
  lime: {
    spearman_global: number;
    sinal_top3_igual: number;
    principal_igual: number;
    lime_principal_vasos: number;
  };
  figuras: { nome: string; legenda: string }[];
}

export interface ExemploRaioX {
  id: string;
  arquivo: string;
  idade_anos: number;
  idade_meses: number;
  descricao: string;
}

export interface ExemploCardiaco {
  id: string;
  titulo: string;
  dados: DadosCardiacos;
}

export interface Exemplos {
  raio_x: ExemploRaioX[];
  cardiaco: ExemploCardiaco[];
}
