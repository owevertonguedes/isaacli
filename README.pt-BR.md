# isaacli

**Um agente de código para linha de comando que executa seus comandos em um sandbox do qual ele não sai, feito para ser útil com um modelo que cabe em 4 GB de VRAM.**

*[Read in English](README.md)*

Todo agente de código lê e edita arquivos. O que separa um do outro é o que acontece quando ele executa um comando. Aqui o usuário autoriza um comando que escreve fora do workspace, e mesmo assim ele não consegue:

![O agente pede permissão, o usuário autoriza, e o comando falha assim mesmo com sistema de arquivos somente leitura](docs/assets/demo.gif)

*Gravado com o Qwen4-35B-A3B a dois bits (UD-IQ2_XS), servido pelo llama.cpp numa GTX 1650 com 4 GB de VRAM e 16 GB de RAM, reproduzido a 2x. Os tokens por segundo são daquele modelo naquela máquina, não do isaacli.*

A permissão foi dada e o comando rodou: `/etc` é somente leitura dentro do sandbox, então nada foi escrito. O harness também contradiz o resumo do próprio modelo sempre que um comando falha.

## Começando

Linux, Python 3.10+ e `bwrap` (o pacote `bubblewrap`).

```bash
git clone https://github.com/owevertonguedes/isaacli.git
cd isaacli
./isaacli install   # um link em ~/.local/bin, sem sudo
isaacli setup       # idioma, motor, modelo e contexto
isaacli
```

Você não precisa ter um servidor de modelo antes: o setup mostra o que esta máquina já tem e o que cabe nela. Lá dentro, digite `/` para abrir a paleta de comandos ou `/help` para ver a lista.

```bash
isaacli "rode git status e explique o que está pendente"
isaacli --workspace /caminho/do/projeto
isaacli --resume <id-da-sessão>
isaacli uninstall
```

## Onde o modelo roda

| Motor | O que o isaacli faz |
| --- | --- |
| [Ollama](docs/USAGE.md#local-models-through-ollama) | usa o que você já tem e baixa o modelo que você escolher |
| [llama.cpp](docs/INSTALLATION.md#llamacpp-lifecycle) | instala no diretório do seu usuário, ou usa o seu, e serve um arquivo GGUF |
| [API compatível com OpenAI](docs/USAGE.md#openai-compatible-apis) | aceita qualquer endpoint e ID de modelo; um em `localhost` não precisa de chave |
| [Modal](docs/USAGE.md#modal-gpu) | aluga uma GPU por segundo, desligada enquanto você não pergunta; pode cobrar no cartão o que passar do crédito grátis |

Nada chega a um modelo remoto a menos que você configure um.

## O que ele faz

- Edita arquivos, executa comandos e lê páginas da web com um conjunto pequeno de ferramentas, que modelos pequenos conseguem usar.
- Pergunta antes de tudo que está fora da política padrão: uma vez, neste workspace ou sempre.
- Guarda sessões que você pode retomar e segue o `AGENTS.md` do seu projeto.
- Sugere modelos pela tarefa que você declara, com a fonte de cada nota na linha.
- Fala inglês e português do Brasil.
- Dá a um agente um computador só dele: o [`isaacli vm`](docs/USAGE.md#agent-in-a-virtual-machine) monta uma máquina virtual onde ele usa o terminal, o Chrome e a tela enquanto você assiste e assume quando quiser.

## Segurança

Os comandos rodam dentro do `bwrap`, com o workspace como único lugar gravável entre os seus arquivos, sob um filtro seccomp e tetos de memória, processos e CPU. Quando uma camada não existe na sua máquina, a saída avisa com `NOTE:`. Cada uma é provada por uma checagem que planta a falha e confirma que nada aconteceu, não pela leitura da mensagem de recusa.

Isso limita o que um modelo pode fazer por acidente. Não é barreira contra uma máquina ou conta comprometida, as sessões ficam guardadas em texto puro, e um motor remoto recebe a conversa. O `isaacli agent` não tem sandbox, e é por isso que só abre dentro daquela máquina virtual. [Segurança e privacidade](docs/SECURITY.md) traz os detalhes.

## Limites

- Um modelo pequeno continua sendo um modelo pequeno: o isaacli deixa o uso de ferramentas mais confiável, não o conhecimento maior.
- Linux é onde ele é desenvolvido e testado.
- Não é uma IDE.

## Documentação

- [Uso](docs/USAGE.md): motores, comandos, permissões, sessões e a máquina virtual
- [Instalação](docs/INSTALLATION.md): instalação, Flatpak, remoção e recuperação
- [Segurança e privacidade](docs/SECURITY.md): o que o sandbox alcança, dados guardados e limites atuais
- [Medições](docs/benchmarks/README.md): o que cada modelo fez, em qual máquina e em que data
- [Arquitetura](docs/ARCHITECTURE.md): módulos, fluxo de dados e invariantes
- [Contribuindo](CONTRIBUTING.md): ambiente de desenvolvimento, testes e regras de convivência

## Contribuindo

Testou? [Comece uma conversa](https://github.com/owevertonguedes/isaacli/discussions) ou [abra uma issue](https://github.com/owevertonguedes/isaacli/issues/new) com a sua placa, o modelo e o que aconteceu, mesmo que tudo tenha funcionado. Falhas em outro hardware são o que mais ajuda.

[AGPLv3](LICENSE): livre para usar, estudar e modificar. Oferecer o isaacli como serviço de rede fechado exige licença comercial, e um pull request concede o direito de incluí-lo em uma; veja [LICENSING.md](LICENSING.md).
