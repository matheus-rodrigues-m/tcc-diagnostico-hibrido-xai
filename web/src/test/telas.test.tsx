import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../lib/api";
import campos from "./dados/campos.json";
import cardiacoC01 from "./dados/cardiaco_C01.json";
import conteudo from "./dados/conteudo.json";
import exemplos from "./dados/exemplos.json";
import hospitais from "./dados/hospitais.json";
import modelos from "./dados/modelos.json";
import previaDicom from "./dados/previa_dicom.json";
import raioxR02 from "./dados/raiox_R02.json";
import raioxR04 from "./dados/raiox_R04.json";
import raioxR02Hospital from "./dados/raiox_R02_hospital.json";
import raioxR02NaoUsar from "./dados/raiox_R02_nao_usar.json";
import raioxR06 from "./dados/raiox_R06.json";
import raioxR06Hospital from "./dados/raiox_R06_hospital.json";
import status from "./dados/status.json";
import { renderizarApp } from "./renderizar";

// A API é simulada com respostas reais da API local (salvas em ./dados, imagens trocadas por 1
// pixel). Os testes usam a tela como o usuário: papéis, rótulos e textos visíveis.
const m = vi.hoisted(() => ({
  status: vi.fn(),
  conteudo: vi.fn(),
  campos: vi.fn(),
  cardiaco: vi.fn(),
  previa: vi.fn(),
  raioX: vi.fn(),
  modelos: vi.fn(),
  ficha: vi.fn(),
  exemplos: vi.fn(),
  arquivoExemplo: vi.fn(),
  hospitais: vi.fn(),
}));
vi.mock("../lib/api", async (original) => ({ ...(await original<typeof import("../lib/api")>()), api: m }));

beforeEach(() => {
  vi.clearAllMocks();
  m.status.mockResolvedValue(status);
  m.conteudo.mockResolvedValue(conteudo);
  m.campos.mockResolvedValue(campos);
  m.exemplos.mockResolvedValue(exemplos);
  m.modelos.mockResolvedValue(modelos);
  m.ficha.mockResolvedValue({ modulo: "raiox_pediatrico", markdown: "# Ficha de teste\n\n| a | b |\n|---|---|\n| 1 | 2 |" });
  m.cardiaco.mockResolvedValue(cardiacoC01);
  m.raioX.mockResolvedValue(raioxR02);
  m.previa.mockResolvedValue({ ...previaDicom, idade_dicom: null, formato: "imagem" });
  m.hospitais.mockResolvedValue(hospitais);
  m.arquivoExemplo.mockImplementation(async (nome: string) => new File(["x"], nome, { type: "image/jpeg" }));
});

describe("estrutura e navegação", () => {
  it("barra com os 4 destinos, estado dos modelos e aviso fixo", async () => {
    renderizarApp("/");
    const nav = screen.getByRole("navigation", { name: "Principal" });
    for (const nome of ["Início", "Raio-X", "Risco cardíaco", "Modelos e evidências"]) {
      expect(within(nav).getByRole("link", { name: nome })).toBeInTheDocument();
    }
    expect(within(nav).getByRole("link", { name: "Início" })).toHaveAttribute("aria-current", "page");
    expect(await screen.findByRole("button", { name: /Estado dos modelos: Modelos prontos \(GPU\)/ })).toBeInTheDocument();
    expect(await screen.findByText(/^Apoio à decisão, não diagnóstico/)).toBeInTheDocument();
    expect(document.title).toBe("Segunda Leitura");
  });

  it("mostra 'carregando' enquanto os modelos sobem e 'servidor desligado' sem servidor", async () => {
    m.status.mockResolvedValueOnce({ ...status, modelos: { raio_x: "carregando", cardiaco: "pronto" } });
    renderizarApp("/");
    expect(await screen.findByRole("button", { name: /Carregando modelos/ })).toBeInTheDocument();
  });

  it("servidor desligado vira estado visível, não erro técnico", async () => {
    m.status.mockRejectedValue(new ApiError("sem servidor", 0));
    renderizarApp("/");
    expect(await screen.findByRole("button", { name: /Servidor desligado/ })).toBeInTheDocument();
  });

  it("tema escuro por padrão; o botão alterna e lembra a escolha", async () => {
    const u = userEvent.setup();
    renderizarApp("/");
    expect(document.documentElement.dataset.tema).toBe("escuro");
    await u.click(screen.getByRole("button", { name: "Usar tema claro" }));
    expect(document.documentElement.dataset.tema).toBe("claro");
    expect(localStorage.getItem("sl.tema")).toBe("claro");
    expect(screen.getByRole("button", { name: "Usar tema escuro" })).toBeInTheDocument();
  });

  it("endereço inexistente leva a uma página com saída", async () => {
    renderizarApp("/nao-existe");
    expect(screen.getByRole("heading", { name: "Página não encontrada" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Voltar ao início" })).toHaveAttribute("href", "/");
  });
});

describe("raio-X", () => {
  it("sem arquivo e idade, o botão diz o que falta", () => {
    renderizarApp("/raio-x");
    expect(screen.getByRole("button", { name: /Analisar radiografia/ })).toBeDisabled();
    expect(screen.getByText("Envie uma radiografia para analisar.")).toBeInTheDocument();
  });

  it("arquivo + idade → resultado com escala, concordância, alerta e mapa", async () => {
    const u = userEvent.setup();
    const { container } = renderizarApp("/raio-x");
    await u.upload(container.querySelector<HTMLInputElement>("#arquivo")!, new File(["x"], "r02.jpeg", { type: "image/jpeg" }));
    expect(await screen.findByText("r02.jpeg")).toBeInTheDocument();
    await u.type(screen.getByLabelText("Anos"), "4");
    expect(screen.getByText(/Módulo pediátrico \(menor de 18 anos\)/)).toBeInTheDocument();
    await u.click(screen.getByRole("button", { name: /Analisar radiografia/ }));

    expect(m.raioX).toHaveBeenCalledWith(expect.any(File), 4, 0, "");
    const titulo = await screen.findByRole("heading", { name: "Padrão compatível com pneumonia" });
    expect(titulo).toHaveFocus();
    expect(screen.getByText("> 99%")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Probabilidade > 99% numa escala de 0 a 100%; limiar de decisão em 50%, acima dele/ })).toBeInTheDocument();
    expect(screen.getByText("As 3 redes concordam")).toBeInTheDocument();
    const alertas = screen.getByRole("list", { name: "Alertas do resultado" });
    expect(within(alertas).getByText("Validado só em um hospital")).toBeInTheDocument();
    expect(within(alertas).getByText("Alerta:")).toBeInTheDocument();
    expect(screen.getByTestId("camada-mapa")).toHaveStyle({ opacity: "1" });
  });

  it("sem mapa de evidência, diz que nenhuma região aumentou a chance (D5.43)", async () => {
    m.raioX.mockResolvedValue({ ...raioxR02, mapa: null, gradcam: { ...raioxR02.gradcam, mass: null, null_seeds: 3 } });
    renderizarApp("/raio-x?exemplo=R02");
    await screen.findByRole("heading", { name: "Padrão compatível com pneumonia" });
    expect(screen.getByText(conteudo.gradcam_nulo)).toBeInTheDocument();
    expect(screen.queryByText(conteudo.gradcam_legenda)).not.toBeInTheDocument();
    expect(screen.queryByTestId("camada-mapa")).not.toBeInTheDocument();
  });

  it("resumo imprimível: botão, tema claro e detalhes abertos só durante a impressão (7.11)", async () => {
    const u = userEvent.setup();
    const imprimir = vi.spyOn(window, "print").mockImplementation(() => {});
    renderizarApp("/raio-x?exemplo=R02");
    await screen.findByRole("heading", { name: "Padrão compatível com pneumonia" });
    await u.click(screen.getByRole("button", { name: "Imprimir resumo" }));
    expect(imprimir).toHaveBeenCalledTimes(1);
    const detalhes = screen.getByText("Detalhes técnicos").closest("details")!;
    expect(detalhes.open).toBe(false);
    window.dispatchEvent(new Event("beforeprint"));
    expect(document.documentElement.dataset.tema).toBe("claro");
    expect(detalhes.open).toBe(true);
    expect(screen.getByText(/^Segunda Leitura: resumo da radiografia de tórax$/)).toBeInTheDocument();
    window.dispatchEvent(new Event("afterprint"));
    expect(document.documentElement.dataset.tema).toBe("escuro");
    expect(detalhes.open).toBe(false);
    imprimir.mockRestore();
  });

  it("o mapa pode ser escondido para ver só a radiografia", async () => {
    const u = userEvent.setup();
    renderizarApp("/raio-x?exemplo=R02");
    await screen.findByRole("heading", { name: "Padrão compatível com pneumonia" });
    await u.click(screen.getByRole("button", { name: "Ver só a radiografia" }));
    expect(screen.getByTestId("camada-mapa")).toHaveStyle({ opacity: "0" });
    expect(screen.getByRole("button", { name: "Mostrar o mapa" })).toHaveAttribute("aria-pressed", "true");
  });

  it("radiografia fora do domínio é inconclusiva mesmo com a rede positiva; a leitura fica fechada (D7.29)", async () => {
    const u = userEvent.setup();
    m.raioX.mockResolvedValue(raioxR04);
    renderizarApp("/raio-x?exemplo=R04");
    const titulo = await screen.findByRole("heading", {
      name: "Inconclusivo: radiografia diferente das usadas no treino",
    });
    expect(titulo).toHaveFocus();
    expect(screen.queryByText("probabilidade")).not.toBeInTheDocument();
    const alertas = screen.getByRole("list", { name: "Alertas do resultado" });
    // o alerta de domínio vem primeiro
    expect(within(alertas).getAllByRole("listitem")[0]).toHaveTextContent("Radiografia diferente das do treino");
    expect(within(alertas).getByText(/mais distante delas que 99,2% das radiografias de validação/)).toBeInTheDocument();
    const leitura = screen.getByText("Ver a leitura da rede (não validada)");
    expect(leitura.closest("details")).not.toHaveAttribute("open");
    await u.click(leitura);
    expect(leitura.closest("details")).toHaveAttribute("open");
    expect(screen.getByText("padrão compatível com pneumonia")).toBeInTheDocument();
    expect(screen.getByText(/não tem desempenho conhecido em radiografias como esta/)).toBeInTheDocument();
    expect(screen.queryByText(/Só informativo: este detector foi reprovado/)).not.toBeInTheDocument();
    expect(screen.getByText("fora do domínio", { exact: false })).toBeInTheDocument();
    // as notas (calibração da probabilidade) ficam com a leitura, dentro do painel
    expect(within(leitura.closest("details")!).getByRole("list", { name: "Notas" })).toBeInTheDocument();
  });

  it("negativo dentro do domínio volta a ser negativo, com os alertas de escopo e de desacordo (D7.32)", async () => {
    m.raioX.mockResolvedValue(raioxR06);
    renderizarApp("/raio-x?exemplo=R06");
    const titulo = await screen.findByRole("heading", { name: "Sem padrão de pneumonia detectado" });
    expect(titulo).toHaveFocus();
    expect(screen.getByText("probabilidade")).toBeInTheDocument();
    expect(screen.queryByText("Ver a leitura da rede (não validada)")).not.toBeInTheDocument();
    const alertas = screen.getByRole("list", { name: "Alertas do resultado" });
    expect(within(alertas).getByText("Validado só em um hospital")).toBeInTheDocument();
    expect(within(alertas).getByText(/radiografias diferentes das do treino saem como inconclusivas/)).toBeInTheDocument();
    expect(within(alertas).getByText("As 3 redes discordam")).toBeInTheDocument();
    expect(screen.getByText("1 das 3 redes discorda")).toBeInTheDocument();
  });

  it("hospital com validação local: envia o hospital e usa o limiar e a probabilidade dele (7.8c.2)", async () => {
    const u = userEvent.setup();
    m.raioX.mockResolvedValue(raioxR02Hospital);
    const { container } = renderizarApp("/raio-x");
    const escolha = await screen.findByLabelText("Hospital");
    expect(screen.getByText(/Sem hospital, valem o limiar e a probabilidade do treino/)).toBeInTheDocument();
    await u.selectOptions(escolha, "demo_kermany_b");
    expect(screen.getByText("Informe a idade para ver como este hospital usa o módulo.")).toBeInTheDocument();
    await u.upload(container.querySelector<HTMLInputElement>("#arquivo")!, new File(["x"], "r02.jpeg", { type: "image/jpeg" }));
    await screen.findByText("r02.jpeg");
    await u.type(screen.getByLabelText("Anos"), "4");
    expect(screen.getByText(/Validação local de 10\/12\/2026: o limiar e a probabilidade são os deste hospital/)).toBeInTheDocument();
    await u.click(screen.getByRole("button", { name: /Analisar radiografia/ }));
    expect(m.raioX).toHaveBeenCalledWith(expect.any(File), 4, 0, "demo_kermany_b");
    await screen.findByRole("heading", { name: "Padrão compatível com pneumonia" });
    expect(screen.getByText(/Limiar e probabilidade de Hospital de demonstração Kermany/)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /limiar de decisão em 69%, acima dele/ })).toBeInTheDocument();
    expect(screen.getByText("As 3 redes concordam no limiar do módulo")).toBeInTheDocument();
    expect(localStorage.getItem("sl.hospital")).toBe("demo_kermany_b");
  });

  it("com o limiar do hospital, o desacordo das redes continua julgado no limiar do módulo (D7.39)", async () => {
    // R06: margens −0,64, −4,22 e +1,92; no limiar do hospital (5,70) as 3 ficariam do mesmo lado
    m.raioX.mockResolvedValue(raioxR06Hospital);
    renderizarApp("/raio-x?exemplo=R06");
    await screen.findByRole("heading", { name: "Sem padrão de pneumonia detectado" });
    expect(screen.getByText("1 das 3 redes discorda no limiar do módulo")).toBeInTheDocument();
    const alertas = screen.getByRole("list", { name: "Alertas do resultado" });
    expect(within(alertas).getByText("As 3 redes discordam")).toBeInTheDocument();
    expect(within(alertas).getByText(/continua sendo julgada no limiar do módulo/)).toBeInTheDocument();
  });

  it("hospital que reprovou o módulo: nenhuma leitura, só o motivo (7.8c.2)", async () => {
    const u = userEvent.setup();
    m.raioX.mockResolvedValue(raioxR02NaoUsar);
    const { container } = renderizarApp("/raio-x");
    await u.selectOptions(await screen.findByLabelText("Hospital"), "demo_vindr_dev");
    await u.upload(container.querySelector<HTMLInputElement>("#arquivo")!, new File(["x"], "r02.jpeg", { type: "image/jpeg" }));
    await screen.findByText("r02.jpeg");
    await u.type(screen.getByLabelText("Anos"), "4");
    expect(screen.getByText(/reprovou o módulo pediátrico neste hospital: nenhuma leitura será mostrada/)).toBeInTheDocument();
    await u.click(screen.getByRole("button", { name: /Analisar radiografia/ }));
    const titulo = await screen.findByRole("heading", {
      name: "Módulo não usado neste hospital: reprovado na validação local",
    });
    expect(titulo).toHaveFocus();
    expect(screen.queryByText("probabilidade")).not.toBeInTheDocument();
    expect(screen.queryByTestId("camada-mapa")).not.toBeInTheDocument();
    expect(screen.queryByText(/^As 3 redes concordam$|^\d das 3 redes discord/)).not.toBeInTheDocument();
    const alertas = screen.getByRole("list", { name: "Alertas do resultado" });
    expect(within(alertas).getByText("Módulo reprovado neste hospital")).toBeInTheDocument();
    expect(screen.getByText(/Validação local em Hospital de demonstração VinDr/)).toBeInTheDocument();
  });

  it("sem hospitais validados, a escolha de hospital não aparece", async () => {
    m.hospitais.mockResolvedValue({ hospitais: [], problemas: [] });
    renderizarApp("/raio-x");
    await screen.findByRole("button", { name: /Analisar radiografia/ });
    await waitFor(() => expect(m.hospitais).toHaveBeenCalled());
    expect(screen.queryByLabelText("Hospital")).not.toBeInTheDocument();
  });

  it("idade do DICOM é sugerida, mas só entra com confirmação", async () => {
    const u = userEvent.setup();
    m.previa.mockResolvedValue(previaDicom);
    const { container } = renderizarApp("/raio-x");
    await u.upload(container.querySelector<HTMLInputElement>("#arquivo")!, new File(["x"], "exame.dcm"));
    expect(await screen.findByText("O cabeçalho DICOM indica 49 anos.")).toBeInTheDocument();
    expect(screen.getByLabelText("Anos")).toHaveValue("");
    await u.click(screen.getByRole("button", { name: "Usar esta idade" }));
    expect(screen.getByLabelText("Anos")).toHaveValue("49");
    expect(screen.getByText("Módulo adulto (18 anos ou mais).")).toBeInTheDocument();
  });

  it("arquivo ilegível: mensagem do servidor em português, sem travar", async () => {
    const u = userEvent.setup();
    m.previa.mockRejectedValue(new ApiError("Arquivo não reconhecido como imagem. Envie um JPEG, PNG ou DICOM.", 422));
    const { container } = renderizarApp("/raio-x");
    await u.upload(container.querySelector<HTMLInputElement>("#arquivo")!, new File(["x"], "nota.png", { type: "image/png" }));
    expect(await screen.findByText("Não foi possível usar este arquivo")).toBeInTheDocument();
    expect(screen.getByText(/Arquivo não reconhecido/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Escolher arquivo/ })).toBeEnabled();
  });

  it("idade inválida é apontada no campo", async () => {
    const u = userEvent.setup();
    renderizarApp("/raio-x");
    await u.type(screen.getByLabelText("Anos"), "200");
    await u.tab();
    expect(screen.getByText("Informe a idade em anos completos, de 0 a 120.")).toBeInTheDocument();
    expect(screen.getByLabelText("Anos")).toHaveAttribute("aria-invalid", "true");
  });

  it("nova análise limpa tudo", async () => {
    const u = userEvent.setup();
    renderizarApp("/raio-x?exemplo=R02");
    await screen.findByRole("heading", { name: "Padrão compatível com pneumonia" });
    await u.click(screen.getByRole("button", { name: "Nova análise" }));
    expect(screen.getByText("O resultado aparece aqui")).toBeInTheDocument();
    expect(screen.getByLabelText("Anos")).toHaveValue("");
  });
});

describe("risco cardíaco", () => {
  it("ficha em 4 grupos, com unidades e faixas do treino à vista", async () => {
    renderizarApp("/risco-cardiaco");
    for (const g of ["Paciente", "Em repouso", "Teste ergométrico", "Exames de imagem (opcionais)"]) {
      expect(await screen.findByRole("group", { name: g })).toBeInTheDocument();
    }
    expect(screen.getByText("Faixa vista no treino: 94–200 mmHg")).toBeInTheDocument();
    expect(screen.getByRole("radiogroup", { name: "Sexo" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "O que é: Tipo de dor torácica" })).toBeInTheDocument();
  });

  it("calcular com a ficha vazia aponta os campos e não chama o modelo", async () => {
    const u = userEvent.setup();
    renderizarApp("/risco-cardiaco");
    await u.click(await screen.findByRole("button", { name: /Calcular risco/ }));
    expect(m.cardiaco).not.toHaveBeenCalled();
    expect(screen.getAllByText("Informe o valor.")).toHaveLength(5);
    expect(screen.getAllByText("Escolha uma opção.").length).toBeGreaterThan(0);
    expect(screen.getByLabelText("Idade")).toHaveFocus();
  });

  it("valor fora da faixa do treino avisa ao sair do campo", async () => {
    const u = userEvent.setup();
    renderizarApp("/risco-cardiaco");
    await u.type(await screen.findByLabelText("Colesterol total"), "600");
    await u.tab();
    expect(screen.getByText(/Fora da faixa vista no treino \(126–564 mg\/dL\)/)).toBeInTheDocument();
  });

  it("exemplo C01 → faixa indeterminada, escala, top-3 e todas as contribuições", async () => {
    renderizarApp("/risco-cardiaco?exemplo=C01");
    const titulo = await screen.findByRole("heading", { name: "Risco indeterminado" });
    await waitFor(() => expect(titulo).toHaveFocus());
    expect(m.cardiaco).toHaveBeenCalledWith(expect.objectContaining({ age: 63, ca: 0, thal: 6, oldpeak: 2.3 }));
    expect(screen.getByText("38%", { selector: "p" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /faixa indeterminado.*baixo abaixo de 18%, indeterminado de 18% a 54%/ })).toBeInTheDocument();
    expect(screen.getByText(/Indeterminado: a decisão volta ao julgamento clínico/)).toBeInTheDocument();
    const top3 = screen.getByRole("list", { name: "Três maiores contribuições" });
    expect(within(top3).getAllByRole("listitem")).toHaveLength(3);
    expect(within(top3).getByText("Vasos na fluoroscopia")).toBeInTheDocument();
    expect(within(screen.getByRole("list", { name: "Todas as contribuições" })).getAllByRole("listitem")).toHaveLength(13);
  });

  it("mudar a ficha depois do cálculo marca o resultado como desatualizado", async () => {
    const u = userEvent.setup();
    renderizarApp("/risco-cardiaco?exemplo=C01");
    await screen.findByRole("heading", { name: "Risco indeterminado" });
    const idade = screen.getByLabelText("Idade");
    await u.clear(idade);
    await u.type(idade, "64");
    expect(screen.getByText("A ficha mudou depois do cálculo")).toBeInTheDocument();
  });

  it("sem os exames de imagem, explica o modelo reduzido antes do cálculo", async () => {
    renderizarApp("/risco-cardiaco");
    expect(await screen.findByText(/usa o modelo reduzido, menos preciso/)).toBeInTheDocument();
  });

  it("erro do servidor marca o campo certo", async () => {
    const u = userEvent.setup();
    m.cardiaco.mockRejectedValue(new ApiError("idade: valor fora do intervalo aceito (18–100)", 422, ["age"]));
    renderizarApp("/risco-cardiaco?exemplo=C01");
    expect(await screen.findByText("Não foi possível calcular")).toBeInTheDocument();
    expect(screen.getAllByText("idade: valor fora do intervalo aceito (18–100)").length).toBeGreaterThan(0);
    expect(screen.getByLabelText("Idade")).toHaveAttribute("aria-invalid", "true");
    await u.type(screen.getByLabelText("Idade"), "1");
    expect(screen.getByLabelText("Idade")).toHaveAttribute("aria-invalid", "false");
  });
});

describe("modelos e evidências", () => {
  it("4 módulos com desempenho e limites, ficha completa e integridade", async () => {
    const u = userEvent.setup();
    renderizarApp("/modelos");
    expect(await screen.findByRole("heading", { name: "Os quatro módulos" }, { timeout: 10000 })).toBeInTheDocument();
    for (const n of ["Raio-X pediátrico", "Raio-X adulto", "Cardíaco completo", "Cardíaco reduzido"]) {
      expect(screen.getByRole("heading", { name: n })).toBeInTheDocument();
    }
    expect(screen.getByText("Integridade conferida")).toBeInTheDocument();
    expect(screen.getByText("0,99")).toBeInTheDocument(); // AUC do pediátrico
    expect(await screen.findByRole("heading", { name: "Ficha de teste" })).toBeInTheDocument();
    await u.click(screen.getByRole("tab", { name: "Cardíaco completo" }));
    expect(m.ficha).toHaveBeenLastCalledWith("cardiaco_completo");
    expect(screen.getByText(/Por isso a tela mostra as 3 maiores contribuições/)).toBeInTheDocument();
  });
});

describe("acessibilidade (7.9)", () => {
  it("o menu muda o <html>, lembra as escolhas e restaura o padrão", async () => {
    const u = userEvent.setup();
    renderizarApp("/");
    await u.click(screen.getByRole("button", { name: "Acessibilidade" }));
    const menu = await screen.findByRole("dialog", { name: "Acessibilidade" });
    const raiz = document.documentElement;

    await u.click(within(menu).getByRole("radio", { name: "150%" }));
    expect(raiz.dataset.tamanho).toBe("150");
    for (const [rotulo, atributo, valor] of [
      ["Alto contraste", "contraste", "alto"],
      ["Reduzir movimento", "movimento", "reduzido"],
      ["Espaçamento amplo", "espacamento", "amplo"],
      ["Fonte de leitura facilitada", "fonte", "facilitada"],
      ["Foco reforçado", "foco", "reforcado"],
    ] as const) {
      const caixa = within(menu).getByRole("checkbox", { name: new RegExp(rotulo) });
      await u.click(caixa);
      expect(caixa).toBeChecked();
      expect(raiz.dataset[atributo]).toBe(valor);
    }
    expect(JSON.parse(localStorage.getItem("sl.acessibilidade")!)).toEqual({
      tamanho: 150, contraste: true, movimento: true, espacamento: true, fonte: true, foco: true,
    });
    // a descrição de cada opção é lida junto com ela
    expect(within(menu).getByRole("checkbox", { name: "Alto contraste" })).toHaveAccessibleDescription(
      "Texto com contraste de pelo menos 7:1, nos dois temas.",
    );

    await u.click(within(menu).getByRole("button", { name: "Restaurar o padrão" }));
    expect(raiz.dataset.tamanho).toBe("100");
    expect(raiz.dataset.contraste).toBeUndefined();
    expect(within(menu).getByRole("button", { name: "Restaurar o padrão" })).toBeDisabled();
  });

  it("Alt+2 vai para o Raio-X, Alt+3 para o Risco cardíaco, Alt+0 abre o menu", async () => {
    const u = userEvent.setup();
    const { roteador } = renderizarApp("/");
    await u.keyboard("{Alt>}2{/Alt}");
    expect(roteador.state.location.pathname).toBe("/raio-x");
    await u.keyboard("{Alt>}3{/Alt}");
    expect(roteador.state.location.pathname).toBe("/risco-cardiaco");
    await u.keyboard("{Alt>}0{/Alt}");
    const menu = await screen.findByRole("dialog", { name: "Acessibilidade" });
    expect(within(menu).getByText("Raio-X")).toBeInTheDocument(); // lista de atalhos
  });
});
