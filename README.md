<<<<<<< HEAD
# Simulador de sistema coerente digital

Este repositório é o ponto de partida do [simcopy](https://github.com/gbozelli/SimCOPy). Aqui estão os notebooks e o script que originaram o simulador, e a primeira tentativa de separar esse código em módulos.
Ele fica guardado como referência: os erros abaixo estão declarados, mas não serão corrigidos aqui. As correções estão no simcopy.

Antes, algumas definições:
- Notebooks: os seis notebooks de aula escritos pelo professor, do sistema coerente simplificado até o sistema com duas polarizações e fibra,
- Script original: 'professor/draft.py', que é o notebook 6 exportado para Python, sem nenhuma alteração,
- Versão consertada: 'professor/draft_fixed.py', o script original reorganizado para rodar do começo ao fim. Por padrão, ela mantém os erros de física, e só corrige parte deles se for pedido,
- Versão modular: a pasta 'src', em que cada função do script original virou um arquivo.

## Pastas

- 'professor': os notebooks 1 a 6, o script original e a versão consertada,
- 'src': a versão modular. O 'test.py' simula um canal e varre a potência de lançamento, e o 'test2.py' simula quatro canais,
- '6_digitalcoherentsystem_dp_fiber_solved.py': um resumo do notebook 6, sem as funções.

## Diagramas

### De onde veio cada versão

```mermaid
flowchart LR
    notebooks["Notebooks 1 a 5"] --> nb6["Notebook 6"]
    nb6 --> original["Script original"]
    nb6 --> modular["Versão modular (src)"]
    original --> consertada["Versão consertada"]
    consertada --> simcopy["simcopy"]
    modular --> simcopy
```

### Caminho do sinal

Esse é o caminho do sinal no script original, e a versão modular segue quase o mesmo. O oscilador local é o laser do receptor, e o filtro óptico só entra quando há mais de um canal.

```mermaid
flowchart TD
    subgraph tx["Transmissor"]
        bits["Geração de bits"] --> simbolos["Símbolos QAM"]
        simbolos --> quadro["Quadro: zeros, sincronismo, informação, zeros"]
        quadro --> dac["DAC (pulso de Nyquist)"]
        laser_tx["Laser"] --> divisor["Divisão 50/50 entre X e Y"]
        divisor --> mzm["Quatro MZMs (I e Q, em X e Y)"]
        dac --> mzm
    end

    subgraph enlace["Enlace"]
        edfa["EDFA"] --> ssfm["Passo da fibra (SSFM)"]
        ssfm --> giro["Rotação de polarização"]
        giro -->|"próximo passo"| ssfm
    end

    subgraph rx["Receptor"]
        filtro["Filtro óptico"] --> hibrida["Híbridas 90°"]
        lo["Oscilador local"] --> hibrida
        hibrida --> fotodiodos["Fotodiodos balanceados"]
        fotodiodos --> dsp["DSP: dispersão, sincronismo e fase"]
        dsp --> ber["Decisão e BER"]
    end

    mzm --> edfa
    giro --> filtro
```

## Decisões

Aqui estão as decisões do código original. Algumas continuam no simcopy, e outras são justamente a causa dos erros da próxima seção.

### Sinal

O sinal é um vetor solto, sem nenhuma informação sobre o que ele é. Não dá pra saber se ele é elétrico ou óptico, nem qual é a taxa de amostragem. Essas informações andam separadas, em outras variáveis, e quem chama a função precisa passar o conjunto certo.
O sinal óptico tem sempre duas polarizações, uma em cada linha da matriz.

### Transmissor

O laser é quase-monocromático: potência constante, com ruído de fase dado pela largura de linha. A luz é dividida igualmente entre as duas polarizações, e cada uma é modulada por dois MZMs, um para I(t) e outro para Q(t).
Os braços do MZM têm perdas diferentes (2 dB e 3 dB, por padrão), e é isso que define a razão de extinção, de 24,8 dB. Não é um erro, mas a razão de extinção não aparece como parâmetro em lugar nenhum.

### Enlace

A fibra é resolvida pelo método SSFM: em cada passo, a atenuação e a dispersão cromática são aplicadas na frequência, e o efeito Kerr no tempo. O passo é fixo.
O amplificador é um ganho seguido da soma do ruído de ASE.
O código tem uma rotação de polarização, mas não tem PMD (Polarization Mode Dispersion). As duas coisas são diferentes, e a seção de erros explica por quê.

### Receptor

O receptor conhece os bits transmitidos e a sequência de sincronismo, pois as seeds são as mesmas do transmissor. Ele procura o começo do quadro pela correlação com essa sequência, e depois compara os bits decididos com os transmitidos para calcular a BER.

### WDM

Com quatro canais, o multiplexador é a soma dos campos, com os canais separados por 75 GHz. O demultiplexador é um filtro óptico centrado no canal escolhido.

## Erros encontrados

Os erros abaixo foram achados lendo o código e rodando as funções sozinhas, com uma entrada cuja saída é conhecida. Os números dessa seção foram medidos assim, e não estimados. Quando o erro está gravado na própria saída de um notebook, isso está indicado.

### Resumo

"Opcional" quer dizer que a versão consertada só corrige o erro quando é executada com '--fixed'.

| Erro | Script original | Versão consertada | Versão modular |
|---|---|---|---|
| Funções repetidas | sim | corrigido | sim, em dois arquivos |
| Funções que leem variáveis globais | sim | corrigido | corrigido |
| Pico de sincronismo sem verificação | sim | para com um aviso | sim |
| Ruído uniforme no EDFA | sim | opcional | sim |
| Potência de lançamento somando X duas vezes | sim | opcional | corrigido |
| Fibra sem o fator 8/9 | sim | opcional | sim |
| Passo assimétrico na fibra | sim | sim | sim |
| Rotação sorteada a cada passo, sem DGD | sim | opcional | sim |
| Ruído do fotodiodo com o dobro da variância | sim | sim | sim |
| Canais WDM com os mesmos bits | sim | corrigido | corrigido |

### Estrutura

- Funções repetidas: 'fiber', 'QAM_receiver_DP' e 'DPQAM_receiver' aparecem duas vezes no script. As duas 'fiber' são iguais, mas as outras têm corpos diferentes. No notebook, vale a última célula executada, então o resultado depende da ordem em que as células foram rodadas. Isso causou um 'TypeError' que está gravado no notebook 6,
- Variáveis globais: algumas funções leem variáveis que não receberam, como a potência do laser, o vetor de tempo e o número de símbolos. Uma das versões do receptor lê até o sinal do transmissor,
- Função perdida: 'QAM_mod' existe no notebook 6, mas não foi para o script original, que por isso não roda,
- Versão do NumPy: o script usa 'np.complex_', que foi removido no NumPy 2,
- Sincronismo sem verificação: se o pico de correlação cai muito perto do fim do sinal, o receptor lê além da última amostra. Está gravado como 'IndexError' nos notebooks 1 e 6, e ainda acontece no primeiro cenário do 'test.py',
- Bloco de MIMO: é gerado, mas nunca entra no quadro,
- Seeds: o sorteio é global, e é reiniciado dentro do transmissor e do receptor. No script original, a mesma seed define o sincronismo e a informação,
- Parâmetros ignorados: o receptor recebe as seeds de sincronismo, mas usa sempre 0 e 123,
- Gráficos dentro da física: várias funções calculam e desenham ao mesmo tempo, e não dá pra usar o cálculo sem carregar a parte gráfica,
- Entrada alterada: o receptor sobrescreve o sinal que recebeu.

### Transmissor

- Potência de lançamento: em dois trechos do script original, a potência da polarização X é somada duas vezes, no lugar de X mais Y. Como a luz é dividida igualmente, o resultado quase não muda. Se as duas polarizações tivessem potências diferentes, o erro poderia chegar a 3 dB,
- Normalização: os símbolos são divididos pelo maior valor sorteado, e não pelo maior valor do formato. Em sequências curtas, a escala pode mudar de acordo com o sorteio.

### Amplificador

O ruído de ASE deveria ser gaussiano, com média zero. No código, ele usa um sorteio uniforme entre 0 e 1 ('rand' no lugar de 'randn'), e duas coisas acontecem:
- o ruído ganha uma média diferente de zero, ou seja, vira em parte uma portadora constante,
- a parte que realmente varia tem 1/24 da potência correta, cerca de 13,8 dB a menos.

Então o sistema parece melhor do que é. Sem fibra e com 14 GBd, a versão consertada dá BER zero com os erros originais, e cerca de 2e-4 com as correções ligadas.
O 'test2.py' subtrai a média depois do amplificador. Isso resolve a primeira parte, mas não a segunda.

### Fibra

- Fator de Manakov: com duas polarizações e birrefringência aleatória, o efeito Kerr precisa ser multiplicado por 8/9 [1]. Sem ele, a não linearidade fica 12,5% maior,
- Passo assimétrico: cada passo aplica a parte linear inteira, e depois a não linear. A potência usada no efeito Kerr é a do fim do passo, já atenuada, e a fase não linear sai menor. A forma simétrica (metade da parte linear, parte não linear, outra metade) erra menos para o mesmo passo [2],
- Comprimento truncado: o número de passos é arredondado para baixo. Uma fibra de 80,5 km com passo de 1 km propaga só 80 km.

A tabela mostra o efeito do passo assimétrico, para 80 km e 10 mW:

| Passo | Fase não linear (rad) |
|---|---|
| 10 km | 0,2196 |
| 1 km | 0,2725 |
| 100 m | 0,2783 |
| Valor exato | 0,2789 |

### Polarização e PMD

A PMD acontece porque a fibra não é perfeitamente circular: as duas polarizações viajam com velocidades um pouco diferentes, e o eixo dessa diferença muda de forma aleatória ao longo da fibra [3]. São dois ingredientes: o atraso entre as polarizações (DGD) e a rotação. O código só tem a rotação, então ele não simula a PMD.
A rotação que existe também tem problemas:
- ela usa dois ângulos, e uma rotação qualquer precisa de três. Se a luz entra com polarização linear em X, uma rotação só leva a outra polarização linear, e nunca a uma circular ou elíptica. Na esfera de Poincaré, o estado fica preso no equador,
- uma nova rotação é sorteada a cada passo numérico. Mudar o passo, que deveria mudar só a precisão, muda a física.

Depois de vários passos, os estados acabam se espalhando pela esfera inteira. A tabela mostra a variância de duas das coordenadas da esfera, partindo da polarização linear em X. Em um espalhamento uniforme, as duas valem 1/3:

| Número de rotações | Variância de S1 | Variância de S3 |
|---|---|---|
| 1 | 0,499 | 0,000 |
| 2 | 0,373 | 0,250 |
| 3 | 0,343 | 0,314 |
| 10 | 0,333 | 0,334 |

A primeira tentativa de incluir a PMD está em 'src/fiber_with_pmd.py'. Nenhum script usa esse arquivo, e ele não deve ser usado:
- a parte linear do passo inteiro é aplicada nas duas metades. A atenuação e a dispersão saem dobradas: 80 km de fibra atenuam 32 dB, e não 16 dB,
- a dispersão é calculada com as frequências em uma ordem e aplicada em um espectro que está em outra. Um pulso que deveria sair com 21 ps depois de 20 km sai com mais de 1500 ps,
- o DGD de cada passo é sorteado a partir de uma gaussiana, e não de uma distribuição de Maxwell, e a rotação continua presa ao passo numérico,
- também falta o fator 8/9.

### Receptor

- Variância do ruído: a densidade espectral usada é a unilateral, mas ela é multiplicada pela banda inteira da simulação, que já inclui as frequências negativas. O ruído térmico e o de disparo saem com o dobro da variância (3 dB),
- Ruído de disparo: usa a corrente média do sinal todo, e não a corrente de cada instante,
- Polarizações diferentes: no script original, os fotodiodos de X têm responsividade fixa e o dobro da banda dos fotodiodos de Y,
- Formato da saída: com qualquer ruído ligado, a corrente sai como uma matriz de uma linha. Com os dois desligados, sai como um vetor, e o receptor do script original quebra,
- Filtro elétrico: o filtro é elíptico, que distorce a fase, e a ordem dele depende da taxa de amostragem,
- Filtro óptico: é um retângulo perfeito na frequência, o que cria oscilações no tempo. Se a banda dele passa da borda da simulação, o código quebra.

### WDM

No script original, os quatro canais são gerados com as mesmas seeds. Eles saem com os mesmos bits e também com o mesmo ruído de fase do laser. A interferência entre canais idênticos não representa a interferência entre canais independentes.
O 'test2.py' já usa uma seed diferente para a informação de cada canal.

### BER

A BER varia muito de uma execução para outra. Na versão consertada (com os erros de física originais), com dois trechos de 80 km, 0 dBm e 4096 símbolos, só trocar a seed levou a BER de zero até 8e-2. Uma única execução não serve para comparar dois casos, e a diferença entre duas curvas pode ser só sorteio.

### Notebooks

Além dos erros que foram para o script, alguns notebooks têm problemas próprios.
No notebook 2 (laser):
- o ganho diferencial vale 1, quando deveria ser o valor de 4e-20 m² definido no começo do notebook. Com 1, o laser não liga a 20 mA,
- a emissão espontânea é dividida por 1e40, e o ruído é multiplicado por 1e25. São ajustes sem explicação física,
- o ruído cresce com o passo de tempo, e deveria crescer com a raiz dele,
- na equação da fase, falta multiplicar a variação pelo passo de tempo,
- em uma das células de modulação, o mínimo do sinal é calculado com a função de máximo.

No notebook 3 (laser e modulador), o desvio de frequência do laser tem o sinal oposto ao do script original.

No notebook 4 (amplificadores e receptores):
- o amplificador e o fotodiodo leem variáveis globais, no lugar do que receberam,
- o fotodiodo ignora as opções que desligam os ruídos,
- o gerador de sinal usa uma exponencial real, quando deveria ser complexa. Com frequência zero, que é o caso usado, não faz diferença.

### Versão modular

Separar as funções em arquivos resolveu as variáveis globais, a soma da potência e as seeds dos canais. O que continua ou apareceu nela:
- 'QAM_receiver_DP' e 'DPQAM_receiver' existem em dois arquivos, em versões diferentes,
- o primeiro cenário do 'test.py' para com o erro de sincronismo descrito acima, e a varredura de potência não chega a rodar,
- o 'test2.py' calcula o filtro óptico de cada canal, mas entrega ao receptor o sinal sem filtro,
- a BER não bateu com a do VPI. Os erros do amplificador, da fibra e do fotodiodo continuam nessa versão, mas não medimos quanto cada um pesa nessa diferença.

## O que mudou no simcopy

- o sinal carrega o domínio, a taxa de amostragem e o canal, e não é mais um vetor solto,
- as funções recebem tudo o que usam, sem variáveis globais,
- cada componente tem o próprio sorteio, então ligar ou desligar um ruído não muda os outros,
- a ASE é gaussiana, e o ruído do fotodiodo tem a variância correta,
- a fibra usa o passo simétrico, com o fator 8/9 e um passo que se adapta à potência,
- a PMD tem DGD e rotação, sorteada igualmente em toda a esfera,
- os gráficos ficam fora da física.

## Como executar

A versão consertada precisa do NumPy, do SciPy e do Matplotlib:

```bash
python professor/draft_fixed.py --scenario b2b
python professor/draft_fixed.py --scenario b2b --fixed
```

Os cenários são 'b2b' (sem fibra), 'span', 'wdm', 'sweep-power' e 'sweep-length'. Os resultados vão para a pasta 'resultados'.
Para a versão modular, com quatro canais:

```bash
cd src
python test2.py
```

## Referências

[1] D. Marcuse, C. R. Menyuk, P. K. A. Wai, "Application of the Manakov-PMD equation to studies of signal propagation in optical fibers with randomly varying birefringence", J. Lightwave Technol. 15(9), 1735–1746 (1997).

[2] G. P. Agrawal, "Nonlinear Fiber Optics", Academic Press.

[3] J. P. Gordon, H. Kogelnik, "PMD fundamentals: Polarization mode dispersion in optical fibers", PNAS 97(9), 4541–4550 (2000).
=======
# Digital Coherent System Simulator

A modular **digital coherent communication system simulator** implemented in Python.  
This project provides an end-to-end simulation framework for baseband digital signal processing (DSP) chains used in modern coherent communication systems, with emphasis on performance evaluation and research-oriented experimentation.

The simulator is intended for use in **digital and optical communications research**, enabling analysis of modulation schemes, channel impairments, receiver DSP algorithms, and Bit Error Rate (BER) performance.

---

## Overview

Coherent communication systems transmit complex baseband signals that are affected by linear and stochastic impairments introduced by the channel. At the receiver, digital signal processing techniques are employed to mitigate these effects and recover the transmitted information with minimal error probability.

This simulator implements a structured and extensible DSP chain analogous to real-world coherent transceivers, allowing controlled experimentation and performance analysis.

Main features include:

- Transmitter-side digital modulation and pulse shaping
- Channel modeling with noise and carrier impairments
- Receiver-side DSP blocks for synchronization and equalization
- BER computation and constellation analysis
- Modular architecture for research and algorithm development

---

## Repository Structure

```
src/
├── transmitter/           # Transmitter DSP blocks and modulation
├── channel/               # Channel models and impairments
├── receiver/              # Receiver DSP algorithms
├── utils/                 # Utility and helper functions
├── config.py              # Global simulation parameters
└── main.py                # Simulation entry point
```

---

## Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/gbozelli/DigitalCoherentSystemSimulator.git
cd DigitalCoherentSystemSimulator
pip install -r requirements.txt
```

---

## System Architecture

The simulator follows a conventional coherent communication pipeline:

1. **Bit Generation and Mapping**  
   Random bit sequences are generated and mapped to complex symbols according to the selected modulation scheme.

2. **Pulse Shaping**  
   Transmit filtering is applied to limit signal bandwidth and reduce intersymbol interference.

3. **Channel Modeling**  
   The signal is impaired by additive noise and carrier distortions, emulating practical transmission conditions.

4. **Receiver DSP Chain**  
   - Matched filtering  
   - Timing recovery (optional)  
   - Adaptive equalization  
   - Carrier frequency and phase recovery  

5. **Demodulation and Performance Evaluation**  
   Detected symbols are demapped into bits and compared against the transmitted sequence to compute BER.

Each block is configurable and can be independently modified or replaced.

---

## Modules Description

### Transmitter

- **Bit Source**: Pseudo-random binary sequence generation  
- **Symbol Mapper**: Mapping to complex constellations (e.g., QAM)  
- **Pulse Shaping Filter**: Typically Root-Raised Cosine (RRC)

### Channel

- **AWGN Channel**: Additive white Gaussian noise  
- **Phase Noise**: Random carrier phase variations  
- **Frequency Offset**: Carrier frequency mismatch

### Receiver

- **Matched Filter**: Maximizes signal-to-noise ratio  
- **Equalizer**: Adaptive linear equalization (e.g., LMS, CMA)  
- **Carrier Recovery**: Estimation and correction of phase and frequency offsets  
- **Timing Recovery**: Optional symbol timing estimation

---

## Running Simulations

A typical simulation can be executed via:

```bash
python src/main.py --modulation 16qam --snr 20 --num-samples 1000000 --equalizer lms
```

Common parameters include:

| Parameter | Description |
|---------|-------------|
| `--modulation` | Modulation format (e.g., QPSK, 16QAM) |
| `--snr` | Signal-to-noise ratio in dB |
| `--num-samples` | Number of transmitted symbols |
| `--equalizer` | Equalization algorithm |

---

## Output Metrics

The simulator provides quantitative and qualitative performance indicators:

- Bit Error Ratio (BER)
- Constellation diagrams
- Equalizer convergence behavior

These outputs facilitate direct comparison between algorithms and system configurations.

---

## Research Applications

This simulator is suitable for:

- Performance evaluation of coherent DSP algorithms
- Study of modulation formats under channel impairments
- Testing adaptive equalization and carrier recovery techniques
- Integration with optimization or machine-learning-based DSP approaches

---

## License

This project is released under the MIT License.
>>>>>>> 8389a7334a8f13e4cee69b6c46647807ea6ff2a6
