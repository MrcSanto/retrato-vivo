# Roteiro da apresentação (30/11)

**Até 7 minutos. Mostrar, não explicar.** A ordem é a mesma do vídeo demonstrativo. O **Marcos
Paulo fica na tela o tempo todo** (`python -m retrato_vivo.gui`), e quem fala narra por cima com uma
ou duas frases. Explicação técnica só se o professor perguntar ([fim da página](#se-o-professor-perguntar)).

**Uma foto conduz quase tudo:** uma foto de família fotografada com o celular passa pela
perspectiva, pela restauração, pela cor, pelos rostos e vira Retrato Vivo. Depois vem uma selfie
para a Máquina do tempo. São só **duas fotos para abrir**.

| Tempo | Quem fala | Na tela |
|---|---|---|
| 0:00 | Marcos Paulo | A foto do celular, torta, como foi tirada |
| 0:20 | Marco | Foto de celular: a perspectiva desentorta e recorta |
| 1:00 | Igor | Restauração: antes e depois, mapa de danos |
| 2:00 | Marco | Cor, rosto e bordas |
| 3:00 | Igor | Retrato Vivo e Máquina do tempo |
| 4:45 | Marcos Paulo | Fechamento e perguntas |

Meta: **cerca de 5:30**, com folga para interrupções.

---

## Antes de começar

- [ ] De preferência, usar o **notebook do Igor (RTX 4080)**: o Retrato Vivo leva de 2 a 4 s, contra
      cerca de 33 s na CPU.
- [ ] Modelos já baixados (`python -m retrato_vivo modelos`) e o roteiro passado uma vez, para tudo
      carregar.
- [ ] A pasta com as fotos de família copiada para o notebook (fora do repositório).
- [ ] Uma selfie de reserva, caso o professor não queira tirar.
- [ ] **Plano B:** o MP4 do Retrato Vivo salvo e o link do vídeo demonstrativo aberto numa aba.
- [ ] **Interface aberta com a foto do celular**, "Foto tirada do celular" **desmarcada** e
      "Colorir" e "Melhorar rostos" **ligados**.
- [ ] Notebook na tomada, notificações desligadas.

**Regra de ouro para o Marcos Paulo:** depois de clicar em "Criar Retrato Vivo", não mexer em
nenhum controle do painel até o vídeo aparecer, porque mexer descarta o vídeo. Trocar de aba pode.

---

## O roteiro

### 0:00 · Abertura · Marcos Paulo (20 s)

- **Tela:** a foto do celular, torta e com a mesa em volta.
- **Fala:** "Esta é uma foto de família, fotografada com o celular. O Retrato Vivo restaura fotos
  antigas com processamento de imagens e redes neurais. Eu fico na tela e cada um mostra a sua parte."

### 0:20 · Foto de celular · Marco (40 s)

- **Marcos Paulo:** marca **"Foto tirada do celular"** → aba **Perspectiva** (o papel contornado em
  verde) → aba **Antes e depois**.
- **Fala:** "Quem não tem scanner fotografa a foto com o celular. O sistema acha o papel,
  desentorta e recorta. Se errar um canto, dá para arrastar."

### 1:00 · Restauração · Igor (1 min)

- **Marcos Paulo:** arrasta o divisor do **Antes e depois** devagar → aba **Etapas** → para no
  **mapa de danos**.
- **Fala:** "O sistema mede a foto e só corrige o que ela precisa: amarelado, contraste, riscos,
  manchas. No mapa estão os danos encontrados e o rosto protegido em verde. Os riscos são achados
  por morfologia e por uma rede neural, e preenchidos por outra rede."

### 2:00 · Cor, rosto e bordas · Marco (1 min)

- **Marcos Paulo, se for CPU:** antes de tudo, aba **Retrato Vivo** → **"Criar Retrato Vivo"**, para ele
  processar durante este bloco.
- **Marcos Paulo:** aba **Etapas** → etapa de **colorização** → etapa de **rostos** → aba **Bordas**.
- **Fala:** "A foto era preto e branco. Uma rede previu as cores e outra reconstruiu o rosto. Aqui,
  as bordas: em cima o método clássico, que marca qualquer textura; embaixo uma rede neural, que
  marca só os contornos."

### 3:00 · Retrato Vivo e Máquina do tempo · Igor (1 min 45 s)

- **Marcos Paulo:** aba **Retrato Vivo** (se for GPU, clica em **"Criar Retrato Vivo"** agora).
- **Fala:** "O diferencial: a foto ganha movimento 3D. Uma rede estima a profundidade de cada pixel
  e uma câmera virtual se move."
- **Fala:** "E o contrário: professor, podemos usar uma selfie sua?"
- **Marcos Paulo:** abre a selfie → aba **Máquina do tempo** → **1920** → **"Restaurar de volta"**.
- **Fala:** "A foto de hoje vira foto de 1920, e a restauração desfaz o envelhecimento. É a prova ao
  vivo de que funciona."

### 4:45 · Fechamento · Marcos Paulo (40 s)

- **Marcos Paulo:** aponta a barra de status (danos, tempo, GPU ou CPU) → **"Exportar comparativo"**.
- **Fala:** "Dez redes neurais e processamento de imagens clássico, com a interface explicando cada
  etapa. Roda em qualquer PC e usa a placa de vídeo quando tem. Limitação: um rasgo grande precisa
  ser pintado à mão. Perguntas?"

**Se sobrar tempo:** abrir uma foto que o professor trouxer, ou mostrar a aba **Máscara** (pintar um
rasgo e "Aplicar correções").
**Se faltar tempo:** cortar a aba Bordas.

---

## Se o professor perguntar

Cada um responde pela sua parte, em uma ou duas frases.

**Igor (restauração, Retrato Vivo, Máquina do tempo)**
- **Como acha os riscos?** Morfologia matemática (top-hat e black-hat com retas em 12 direções) mais
  uma rede da Microsoft treinada em fotos antigas. Dentro dos rostos, achados pelo YuNet, a regra fica
  mais rígida.
- **Como apaga?** Telea nos riscos finos, LaMa (rede neural) nos buracos grandes.
- **Como sabem que funciona?** Estragamos fotos boas de propósito e medimos depois de restaurar: PSNR de
  22,6 para 30,7 dB.
- **Retrato Vivo?** Depth Anything estima a profundidade, Otsu separa a pessoa, o LaMa inventa o fundo
  atrás dela e o `cv2.remap` move cada pixel conforme a profundidade (paralaxe).

**Marco (perspectiva, cor, super-resolução, bordas)**
- **Perspectiva?** Canny e Otsu, `approxPolyDP` acha o quadrilátero, testes descartam falsos papéis e a
  homografia (`warpPerspective`) desentorta.
- **Colorização?** No espaço LAB a rede vê só o brilho (L) e prevê a cor (a/b). Juntando com o L
  original, nenhum detalhe se perde. DDColor (2023) é o padrão; Zhang (2016) é a alternativa leve.
- **A cor é a verdadeira?** É a cor provável, aprendida em milhões de fotos.
- **Canny × HED?** O Canny olha o gradiente e marca tudo; o HED foi treinado com contornos desenhados
  por pessoas.
- **Usaram YOLO?** Não. Só precisávamos de rostos: o YuNet, do próprio OpenCV, é leve e dá os pontos
  dos olhos e da boca que o GFPGAN usa para alinhar o rosto.
- **Treinaram as redes?** Não: usamos os pesos oficiais. O trabalho foi o pré e o pós-processamento de
  cada uma, e convertemos o detector de riscos de PyTorch para ONNX.

**Marcos Paulo (interface)**
- **PySide6**, com a restauração numa `QThread`: a janela não trava.
- Aceita qualquer formato, acentos no nome, 16 bits e foto deitada do celular.
- As redes pesadas rodam na GPU (ONNX Runtime + CUDA) quando há NVIDIA e caem para a CPU sozinhas.

Mais detalhes: [COMO_FUNCIONA.md](COMO_FUNCIONA.md) e [DIFERENCIAL.md](DIFERENCIAL.md).

---

## Se algo der errado

| Problema | O que fazer |
|---|---|
| Retrato Vivo demorando | Fazer a Máquina do tempo e voltar a ele depois; ou abrir o MP4 salvo |
| Mexeram num controle e o Retrato Vivo sumiu | Clicar em "Criar" de novo e seguir |
| A perspectiva não achou o papel | Arrastar os 4 cantos na aba Perspectiva (mostra o recurso) |
| A interface fechou | `python -m retrato_vivo.gui` |
| Nada funciona | Mostrar o vídeo demonstrativo |
