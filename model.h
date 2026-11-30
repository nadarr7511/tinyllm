name: Compiler l'app NumWorks
on:
  workflow_dispatch:
  push:
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: 20
      - name: Installer le compilateur ARM
        run: sudo apt-get update && sudo apt-get install -y gcc-arm-none-eabi binutils-arm-none-eabi
      - name: Recuperer le modele d'app NumWorks
        run: git clone --depth 1 https://github.com/numworks/epsilon-sample-app-c template
      - name: Copier nos fichiers
        run: |
          cp main.c nwllm.c nwllm.h model.h template/src/
          if [ ! -f template/src/eadk.h ]; then cp "$(find template -name eadk.h | head -1)" template/src/; fi
          ls -R template | head -50
      - name: Compiler
        run: cd template && make build
      - uses: actions/upload-artifact@v4
        with:
          name: tinyllm-nwa
          path: template/output/
