# isaacli

**Um agente de código para linha de comando que executa seus comandos em um sandbox do qual ele não sai, feito para ser útil com um modelo que cabe em 4 GB de VRAM.**

*[Read in English](README.md)*

Aqui ele recebe um teste que falha, acha o defeito, conserta e roda o teste de novo, com um modelo local numa placa de 4 GB:

![O agente lê o código, conserta o defeito, roda o teste de novo e ele passa](docs/assets/demo.gif)

*Gravado com o Qwen4-35B-A3B a dois bits (UD-IQ2_XS), servido pelo llama.cpp numa GTX 1650 com 4 GB de VRAM e 16 GB de RAM, reproduzido a 4x. No fim, o Ctrl+O abre tudo o que o agente fez, por inteiro. Os tokens por segundo são daquele modelo naquela máquina, não do isaacli.*

Os comandos dele não escrevem fora da pasta do projeto, nem os que você autoriza: dentro do sandbox todo o resto é somente leitura. Quando um comando falha, o próprio isaacli avisa, em vez de confiar no resumo do modelo.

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
- Lê [skills](docs/USAGE.md#skills), guias curtos para um tipo de tarefa, no formato aberto `SKILL.md`, que você escreve ou traz de outro agente.
- Sugere modelos pela tarefa que você declara, e mostra de onde vem cada nota.
- Fala inglês e português do Brasil.
- Dá a um agente um computador só dele: o [`isaacli vm`](docs/USAGE.md#agent-in-a-virtual-machine) monta uma máquina virtual onde ele usa o terminal, o Chrome e a tela enquanto você assiste e assume quando quiser.

## `isaacli` ou `isaacli agent`

O `isaacli` trabalha num projeto seu, dentro de um sandbox. O `isaacli agent` trabalha como uma pessoa num computador, e esse computador é uma máquina virtual. O modelo pode ser o mesmo.

| | `isaacli` | `isaacli agent` |
| --- | --- | --- |
| Onde roda | no seu computador | na máquina virtual que o `isaacli vm create` monta |
| Arquivos que pode mudar | a pasta do projeto | tudo o que está na máquina, nada seu fora dela |
| Comandos | sem internet, no sandbox; pergunta antes do que está fora da política | qualquer um, com direitos de administrador, sem perguntar |
| Instala programas do sistema | não | sim |
| Web | lê o texto de páginas públicas; com o [`isaacli browser`](docs/USAGE.md#web-access) abre, pesquisa e clica, e pergunta antes de escrever ou apertar um botão | abre páginas no Chrome, clica e preenche formulários; os logins são com você |
| Sua rede de casa | só por um comando que você aprovar | não alcança, nem este computador |
| Modelo | local ou pela internet | pela internet, ou local quando você passa a placa de vídeo para a máquina |
| Tela, mouse e teclado | não | sim, com um modelo que enxerga imagens |
| Melhor para | escrever, consertar e revisar o código de um projeto, pesquisar algo | tarefas que pedem os seus logins, programas novos ou um sistema inteiro |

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
