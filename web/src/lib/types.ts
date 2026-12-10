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

/** Resumo da validação local de um módulo num hospital (7.8c.1). */
export interface ValidacaoLocal {
  id: string;
  nome: string;
  modulo: ModuloRaioX;
  veredito: "serve" | "não serve";
  usar: boolean;
  validado_em: string;
  n: number;
  positivos: number;
  auc: number;
  sensibilidade: number;
  especificidade: number;
  sensibilidade_alvo: number;
}

export interface Hospital {
  id: string;
  nome: string;
  modulos: ValidacaoLocal[];
}

export interface Hospitais {
  hospitais: Hospital[];
  problemas: { arquivo: string; motivo: string }[];
}

/** Hospital escolhido na análise (7.8c.2): perfil usado ou não, e o monitoramento. */
export interface HospitalNoResultado {
  id: string;
  nome: string;
  perfil_usado: boolean;
  resumo?: ValidacaoLocal;
  monitoramento?: {
    exames: number;
    janela: number;
    faixa_esperada: [number, number];
    janela_atual: { exames: number; positivos: number };
    alerta: boolean;
  };
}

export interface ResultadoRaioX {
  module: ModuloRaioX;
  /** "nao_usar": a validação local reprovou o módulo no hospital escolhido; sem leitura */
  status: "positivo" | "negativo" | "inconclusivo" | "nao_usar";
  /** leitura da rede (margem ≥ limiar), mesmo quando o status é inconclusivo */
  positive: boolean | null;
  output_text: string;
  /** leitura da rede em palavras; secundária quando o resultado é inconclusivo */
  network_text: string;
  domain: DominioRaioX | null;
  probability: number | null;
  margin: number | null;
  seed_margins: number[];
  agreement: boolean | null;
  /** limiar de margem usado (0 = o do treino do módulo) */
  threshold?: number | null;
  /** limiar do módulo: a concordância das 3 redes é julgada nele, mesmo com hospital (D7.39) */
  module_threshold?: number | null;
  site?: HospitalNoResultado | null;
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
  limiar_probabilidade: number | null;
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
