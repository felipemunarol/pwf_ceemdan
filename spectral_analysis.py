import os
import numpy as np
import matplotlib.pyplot as plt

from PyEMD import EMD
from scipy.signal import hilbert
from scipy.special import rel_entr
from matplotlib.colors import Normalize

plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 17,
    'axes.labelsize': 15,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'legend.fontsize': 13,
})

# ==========================================================
# FUNÇÃO PARA CALCULAR A HHT
# ==========================================================

def calcular_hht(sinal, fs):

    sinal = np.asarray(sinal, dtype=float).ravel()

    # Remove a média
    sinal = sinal - np.mean(sinal)

    n = len(sinal)

    # Decomposição Empirical Mode Decomposition (EMD)
    emd = EMD()
    imfs = emd.emd(sinal)

    if imfs.size == 0:
        raise ValueError("Não foi possível obter IMFs pela EMD.")

    tempos = []
    frequencias = []
    amplitudes = []

    # Transformada de Hilbert de cada IMF
    for imf in imfs:

        sinal_analitico = hilbert(imf)

        # Amplitude instantânea
        amplitude = np.abs(sinal_analitico)

        # Fase instantânea
        fase = np.unwrap(np.angle(sinal_analitico))

        # Frequência instantânea
        frequencia = (
            np.gradient(fase) * fs / (2.0 * np.pi)
        )

        tempo = np.arange(n) / fs

        # Mantém frequências positivas até Nyquist
        mascara = (
            np.isfinite(frequencia) &
            np.isfinite(amplitude) &
            (frequencia > 0) &
            (frequencia <= fs / 2)
        )

        tempos.extend(tempo[mascara])
        frequencias.extend(frequencia[mascara])
        amplitudes.extend(amplitude[mascara])

    return (
        np.asarray(tempos),
        np.asarray(frequencias),
        np.asarray(amplitudes)
    )

# ==========================================================
# CONFIGURAÇÕES
# ==========================================================

PASTA_ENTRADA = "predictions"
PASTA_SAIDA = "predictions"

ARQUIVO_REAL = "y_test_cv.txt"

# Frequência de amostragem
# 1 amostra por intervalo de tempo.
FS = 1.0

os.makedirs(PASTA_SAIDA, exist_ok=True)


# ==========================================================
# IDENTIFICAÇÃO AUTOMÁTICA DOS MODELOS
# ==========================================================

arquivo_real = os.path.join(PASTA_ENTRADA, ARQUIVO_REAL)

if not os.path.isfile(arquivo_real):
    raise FileNotFoundError(
        f"Arquivo com valores reais não encontrado: {arquivo_real}"
    )

MODELOS = {}

for arquivo in os.listdir(PASTA_ENTRADA):

    if arquivo.startswith("y_pred_") and arquivo.endswith("_cv.txt"):

        modelo = arquivo[len("y_pred_"):-len("_cv.txt")]

        MODELOS[modelo] = arquivo

if not MODELOS:
    raise FileNotFoundError(
        f"Nenhum arquivo y_pred_<modelo>_cv.txt encontrado em {PASTA_ENTRADA}"
    )

print("\nModelos identificados:")

for modelo in sorted(MODELOS):
    print(f" - {modelo.upper()}")

# Carrega os valores reais uma única vez
real = np.loadtxt(arquivo_real).ravel()

if not np.all(np.isfinite(real)):
    raise ValueError(
        f"Valores inválidos no arquivo: {arquivo_real}"
    )


# ==========================================================
# ARMAZENAMENTO DOS RESULTADOS
# ==========================================================

resultados_erros = []


# ==========================================================
# FUNÇÃO PARA CALCULAR A FFT
# ==========================================================

def calcular_fft(sinal, fs):

    sinal = np.asarray(sinal, dtype=float).ravel()

    # Remove a média para destacar as oscilações
    sinal = sinal - np.mean(sinal)

    n = len(sinal)

    # FFT unilateral
    espectro = np.fft.rfft(sinal)

    frequencias = np.fft.rfftfreq(
        n,
        d=1.0 / fs
    )

    # Amplitude normalizada
    amplitude = np.abs(espectro) / n

    if n > 1:

        # Duplica as amplitudes das frequências positivas,
        # exceto a componente de Nyquist quando n é par.

        if n % 2 == 0:
            amplitude[1:-1] *= 2

        else:
            amplitude[1:] *= 2

    return frequencias, amplitude


# ==========================================================
# PROCESSAMENTO DOS MODELOS
# ==========================================================

for modelo, arquivo_previsto_nome in sorted(MODELOS.items()):

    print("\n" + "=" * 60)
    print(f"PROCESSANDO MODELO: {modelo.upper()}")
    print("=" * 60)

    arquivo_previsto = os.path.join(
        PASTA_ENTRADA,
        arquivo_previsto_nome
    )

    # ------------------------------------------------------
    # CARREGAMENTO DOS DADOS
    # ------------------------------------------------------

    previsto = np.loadtxt(arquivo_previsto).ravel()

    # Verifica valores inválidos
    if not np.all(np.isfinite(previsto)):

        print(
            f"[AVISO] Valores inválidos no arquivo: "
            f"{arquivo_previsto}"
        )

        continue

    # ------------------------------------------------------
    # GARANTE QUE OS SINAIS TENHAM O MESMO COMPRIMENTO
    # ------------------------------------------------------

    if len(real) != len(previsto):

        print(
            f"[AVISO] Comprimentos diferentes para {modelo.upper()}: "
            f"real={len(real)}, previsto={len(previsto)}"
        )

        print("Os sinais serão truncados para o menor comprimento.")

    n = min(len(real), len(previsto))

    real_modelo = real[:n]
    previsto = previsto[:n]

    if n < 2:

        print(
            f"[AVISO] Dados insuficientes para {modelo.upper()}"
        )

        continue

    # ------------------------------------------------------
    # CALCULA AS FFTs
    # ------------------------------------------------------

    freq_real, amp_real = calcular_fft(real_modelo, FS)

    freq_prev, amp_prev = calcular_fft(previsto, FS)

    # Diferença absoluta entre amplitudes espectrais
    diferenca = np.abs(amp_real - amp_prev)

    # ------------------------------------------------------
    # ERRO ESPECTRAL RELATIVO (%)
    # ------------------------------------------------------

    denominador = np.sum(amp_real)

    if denominador > 0:

        erro_relativo = (
            np.sum(diferenca) / denominador
        ) * 100

    else:

        erro_relativo = np.nan

    resultados_erros.append(
        (modelo.upper(), erro_relativo)
    )

    print(f"Amostras: {n}")

    if np.isfinite(erro_relativo):

        print(
            f"Erro espectral relativo: {erro_relativo:.4f}%"
        )

    else:

        print(
            "Erro espectral relativo: indefinido "
            "(espectro real nulo)"
        )

    # ======================================================
    # GRÁFICO COMPARATIVO
    # ======================================================

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(14, 9),
        sharex=True
    )

    # ------------------------------------------------------
    # ESPECTRO REAL E PREVISTO
    # ------------------------------------------------------

    axes[0].plot(
        freq_real,
        amp_real,
        label="Real",
        linewidth=1.2
    )

    axes[0].plot(
        freq_prev,
        amp_prev,
        label="Previsto",
        linewidth=1.2
    )

    axes[0].set_title(
        f"FFT - Modelo {modelo.upper()}",
        fontsize=20,
        pad=12
    )

    axes[0].set_ylabel("Amplitude", fontsize=18)

    axes[0].legend(fontsize=17)

    axes[1].set_xlabel("Frequência", fontsize=18)

    axes[1].set_ylabel(
        "|A real - A previsto|",
        fontsize=18
    )

    axes[0].grid(
        True,
        alpha=0.3
    )

    # ------------------------------------------------------
    # DIFERENÇA ENTRE OS ESPECTROS
    # ------------------------------------------------------

    axes[1].plot(
        freq_real,
        diferenca,
        label="Diferença absoluta",
        linewidth=1.2
    )

    axes[1].set_xlabel("Frequência")

    axes[1].set_ylabel(
        "|A real - A previsto|"
    )

    axes[1].legend()

    axes[1].grid(
        True,
        alpha=0.3
    )

    # ------------------------------------------------------
    # ERRO ESPECRAL
    # ------------------------------------------------------

    if np.isfinite(erro_relativo):

        axes[1].set_title(
            f"Erro espectral relativo: {erro_relativo:.4f}%",
            fontsize=19,
            pad=10
        )
    plt.tight_layout()

    # ------------------------------------------------------
    # SALVAR GRÁFICO EM PDF
    # ------------------------------------------------------

    arquivo_pdf = os.path.join(
        PASTA_SAIDA,
        f"fft_{modelo}.pdf"
    )

    plt.savefig(
        arquivo_pdf,
        format="pdf",
        bbox_inches="tight"
    )

    # ======================================================
    # KL Divergence / Similarity
    # ======================================================
    
    epsilon = 1e-12

    p = amp_real / np.sum(amp_real)
    q = amp_prev / np.sum(amp_prev)

    p = np.maximum(p, epsilon)
    q = np.maximum(q, epsilon)

    p /= np.sum(p)
    q /= np.sum(q)

    kl_pq = np.sum(rel_entr(p, q))
    kl_qp = np.sum(rel_entr(q, p))

    kl_simetrica = 0.5 * (kl_pq + kl_qp)
    similaridade_kl = np.exp(-kl_simetrica)

    print(f"KL simétrica: {kl_simetrica:.6f}")
    print(f"Similaridade KL: {similaridade_kl * 100:.2f}%")

    # ======================================================
    # HILBERT-HUANG TRANSFORM (HHT)
    # ======================================================

    print("\nCalculando HHT...")

    # HHT da série real
    tempo_real, freq_hht_real, amp_hht_real = calcular_hht(
        real_modelo, FS
    )

    # HHT da série prevista
    tempo_prev, freq_hht_prev, amp_hht_prev = calcular_hht(
        previsto, FS
    )

    # ------------------------------------------------------
    # HHT DOS RESÍDUOS (REAL - PREVISTO)
    # ------------------------------------------------------

    residuos = real_modelo - previsto

    tempo_res, freq_hht_res, amp_hht_res = calcular_hht(
        residuos, FS
    )

    # Escala de cores comum às três representações
    amplitudes_combinadas = np.concatenate([
        amp_hht_real,
        amp_hht_prev,
        amp_hht_res
    ])

    vmax = np.percentile(amplitudes_combinadas, 99)

    if vmax <= 0:
        vmax = 1.0

    normalizacao = Normalize(vmin=0, vmax=vmax)

    # ------------------------------------------------------
    # GRÁFICO HHT
    # ------------------------------------------------------

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14, 12),
        sharex=True
    )

    grafico_real = axes[0].scatter(
        tempo_real,
        freq_hht_real,
        c=amp_hht_real,
        cmap="viridis",
        norm=normalizacao,
        s=8,
        alpha=0.8
    )

    axes[0].set_title(
        f"HHT - Série Real ({modelo.upper()})",
        fontsize=20,
        pad=12
    )

    axes[0].set_ylabel(
        "Frequência (Hz)",
        fontsize=18
    )

    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(
        tempo_prev,
        freq_hht_prev,
        c=amp_hht_prev,
        cmap="viridis",
        norm=normalizacao,
        s=8,
        alpha=0.8
    )

    axes[1].set_title(
        f"HHT - Série Prevista ({modelo.upper()})",
        fontsize=20,
        pad=12
    )

    axes[1].set_xlabel(
        "Tempo (s)",
        fontsize=18
    )

    axes[1].set_ylabel(
        "Frequência (Hz)",
        fontsize=18
    )

    axes[1].grid(True, alpha=0.3)

    # ------------------------------------------------------
    # HHT DOS RESÍDUOS
    # ------------------------------------------------------

    grafico_res = axes[2].scatter(
        tempo_res,
        freq_hht_res,
        c=amp_hht_res,
        cmap="viridis",
        norm=normalizacao,
        s=8,
        alpha=0.8
    )

    axes[2].set_title(
        f"HHT - Resíduos (Real - Previsto) ({modelo.upper()})",
        fontsize=20,
        pad=12
    )

    axes[2].set_xlabel(
        "Tempo (s)",
        fontsize=18
    )

    axes[2].set_ylabel(
        "Frequência (Hz)",
        fontsize=18
    )

    axes[2].grid(True, alpha=0.3)

    fig.subplots_adjust(
        left=0.10,
        right=0.88,
        bottom=0.08,
        top=0.94,
        hspace=0.45
    )

    # Eixo exclusivo para a barra de cores, à direita
    cax = fig.add_axes([0.90, 0.15, 0.025, 0.70])

    fig.colorbar(
        grafico_real,
        cax=cax,
        label="Amplitude instantânea"
    )

    # ------------------------------------------------------
    # SALVAR HHT EM PDF
    # ------------------------------------------------------

    arquivo_hht = os.path.join(
        PASTA_SAIDA,
        f"hht_{modelo}.pdf"
    )

    plt.savefig(
        arquivo_hht,
        format="pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"FFT salva em: {arquivo_pdf}")

    print(f"HHT (real, previsto e resíduos) salva em: {arquivo_hht}")

    plt.close(fig)


# ==========================================================
# RESUMO FINAL DO ERRO ESPECTRAL
# ==========================================================

print("\n" + "=" * 65)
print("RELATÓRIO DE ERRO ESPECTRAL")
print("=" * 65)

if resultados_erros:

    for modelo, erro in resultados_erros:

        if np.isfinite(erro):

            print(
                f"{modelo}: erro espectral relativo = "
                f"{erro:.6f}%"
            )

        else:

            print(
                f"{modelo}: erro indefinido "
                "(espectro real sem amplitude total)."
            )

    # ------------------------------------------------------
    # COMPARAÇÃO ENTRE OS MODELOS
    # ------------------------------------------------------

    erros_validos = [
        (modelo, erro)
        for modelo, erro in resultados_erros
        if np.isfinite(erro)
    ]

    if erros_validos:

        ordenados = sorted(
            erros_validos,
            key=lambda x: x[1]
        )

        print("\nComparação entre os modelos:")

        melhor = ordenados[0]

        print(
            f"Menor erro: {melhor[0]} "
            f"({melhor[1]:.6f}%)"
        )

        if len(ordenados) >= 2:

            segundo = ordenados[1]

            print(
                f"Segundo menor erro: {segundo[0]} "
                f"({segundo[1]:.6f}%)"
            )

else:

    print("Nenhum modelo foi avaliado.")


# ==========================================================
# FINALIZAÇÃO
# ==========================================================

print("\n" + "=" * 65)
print(f"Modelos processados: {len(resultados_erros)}")
print("Processamento concluído.")