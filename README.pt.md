# Sinais de apostas para corridas de galgos e cavalos: um estudo de caso de overfitting

*Português · [English](README.md)*

[![CI](https://github.com/mgomesmarcelo/greyhound-horse-signals/actions/workflows/ci.yml/badge.svg)](https://github.com/mgomesmarcelo/greyhound-horse-signals/actions/workflows/ci.yml)

Um sistema completo de dados para apostas na Betfair Exchange. Ele coleta os dados todos os
dias, calcula sinais com o lucro de cada aposta, mostra tudo em dashboards e envia ordens para um
robô de apostas. O sistema rodou numa VPS, com dinheiro real.

A análise estatística mostrou que a vantagem das estratégias era **overfitting**. O robô foi
desligado e o projeto ficou como estudo de caso: o código, o método e o que deu errado.

## Resultado principal

- As **50 estratégias LAY** criadas no dashboard tinham **A/E de 0,34** no backtest: os galgos
  apostados contra venciam só um terço do que as odds previam. **Fora da amostra, o A/E foi
  0,99**: igual ao mercado.
- Com **dinheiro real** (797 apostas), o resultado foi positivo, mas estatisticamente compatível
  com sorte.
- O preço final da Betfair (BSP) é muito bem calibrado. O forecast da Timeform traz uma
  informação real, porém pequena demais para pagar a comissão e o preço de execução.

![A/E das 50 estratégias no backtest, fora da amostra e com dinheiro real](research/figures/fig2_estrategias.pt.png)

O relatório completo, com o método, os dados e as lições, está em
[research/REPORT.pt.md](research/REPORT.pt.md).

## Como o sistema funciona

```mermaid
flowchart LR
    A["Timeform, Betfair<br/>e Sporting Life"] -->|"Selenium, todo dia"| B["data/<br/>CSV e Parquet"]
    B --> C["Sinais<br/>lucro de back e lay<br/>por corredor"]
    C --> D["Dashboards Streamlit<br/>filtros e estratégias"]
    D -->|"estratégias salvas"| E["Gerador de<br/>dicas diárias"]
    E --> F["API FastAPI<br/>feed CSV com token"]
    F --> G["Robô de apostas<br/>(BF Bot Manager)"]
    C --> H["research/<br/>análise estatística"]
```

1. **Coleta.** Scrapers com Selenium e BeautifulSoup leem os cards e o forecast da Timeform, os
   resultados da Sporting Life e os resultados, BSPs e volumes da Betfair. Os nomes de corredores
   e pistas são normalizados para casar as fontes. Só de galgos foram mais de 33 mil corridas do
   Reino Unido, de set/2025 a jun/2026.
2. **Sinais.** Uma linha por corredor e corrida, com o BSP, o resultado e o lucro de back e de lay,
   já descontada a comissão da Betfair (2% nos galgos, 6,5% nos cavalos).
3. **Dashboards.** Dois apps em Streamlit, com login, para filtrar os sinais por pista,
   categoria, faixa de odds, posição no forecast, trap, horário e dia da semana. Mostram lucro,
   ROI e drawdown, e salvam a estratégia num CSV. O de galgos também simula um stop loss diário.
4. **Execução.** Um gerador transforma as estratégias salvas nas dicas do dia. Uma API FastAPI
   serve essas dicas ao robô de apostas.
5. **Acompanhamento.** Um painel em Node.js mostra o histórico de apostas reais, e um dashboard
   cruza o extrato da Betfair com os sinais do sistema.

A parte de cavalos usa a mesma estrutura, mas não entrou no estudo, que trata só dos galgos.

## Meu papel no projeto

Projeto pessoal, construído ao longo de mais de um ano com assistentes de IA (Cursor e Claude
Code). Atuei como dono do produto (Product Owner): defini o que o sistema devia fazer, validei cada
entrega e tomei as decisões. A IA escreveu o código.

- **Produto:** desenhei o fluxo completo, da coleta diária até o robô de apostas: quais fontes
  usar, quais filtros e estratégias testar, o que cada dashboard mostra e como as dicas chegam ao
  robô.
- **Conhecimento do mercado:** levei para o sistema a lógica das apostas na Betfair: back e lay,
  BSP, comissão e liability.
- **Validação:** testei cada versão nos dashboards, conferindo os números com o esperado. Quando
  algo não batia, eu descrevia o problema até a correção funcionar.
- **Decisão com dados:** pedi um teste rigoroso das estratégias em dados fora da amostra, aceitei
  o resultado negativo e publiquei o projeto como estudo de caso.

Antes da publicação, o projeto ganhou testes automáticos (pytest), lint (ruff) e CI no GitHub
Actions.

## O que aprendi

- **Separar os dados de validação antes de minerar.** Com milhares de combinações de filtros,
  muitas parecem excelentes por puro acaso. Só a validação fora da amostra protege disso.
- **Desconfiar de um backtest bom demais.** Um modelo honesto esperava A/E de 0,956; o backtest
  mostrava 0,34. Uma diferença desse tamanho é sinal de seleção, não de vantagem.
- **Backtest e execução precisam usar o mesmo código.** O gerador de dicas ignorava três filtros
  que o dashboard aplicava: 22% das dicas estavam fora da estratégia testada. A correção pôs os
  filtros num módulo único, usado pelos dois.
- **Testar com o preço disponível na hora da decisão**, e não com o preço final.

## Estrutura do repositório

| Pasta | Conteúdo |
|---|---|
| [`src/core/`](src/core) | Código comum: login, datas, textos, unidades, filtros e CSV das estratégias, driver do Selenium |
| [`src/greyhounds/`](src/greyhounds), [`src/horses/`](src/horses) | Scrapers, geração de sinais e configuração de cada esporte |
| [`src/greyhounds/dashboard/`](src/greyhounds/dashboard), [`src/horses/dashboard/`](src/horses/dashboard) | Código dos dashboards, dividido em módulos: carga dos dados, filtros, métricas, gráficos e um módulo para cada área da tela |
| [`scripts/`](scripts) | Pontos de entrada: pipeline diário, sinais históricos, dashboards, gerador de dicas, API |
| [`scripts/vps_setup/`](scripts/vps_setup) | Arquivos `.bat` usados na VPS Windows |
| [`research/`](research) | Scripts da análise estatística e o relatório |
| [`track_record/`](track_record) | Painel em Node.js do histórico de apostas reais |
| [`tests/`](tests) | Testes unitários (pytest) |

O código e os comentários estão em português.

**Tecnologias:** Python 3.10, pandas, PyArrow, Selenium, BeautifulSoup, Streamlit, Altair,
FastAPI, SciPy, Matplotlib, Node.js/Express, pytest, ruff e GitHub Actions.

## Como rodar

**Os dados não fazem parte do repositório.** Eles são coletados de sites de terceiros e não são
redistribuídos, por causa dos termos de uso das fontes. O histórico de apostas é pessoal. Para usar
o sistema, é preciso rodar a coleta e gerar os próprios dados.

Requisitos: Python 3.10 ou mais novo e o Google Chrome (para os scrapers). Node.js só para o
`track_record`.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; no Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Testes e lint

Não precisam de dados nem de internet.

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

### Comandos principais

Rode todos a partir da raiz do repositório.

| O que faz | Comando |
|---|---|
| Coleta do dia e dicas (galgos / cavalos) | `python -m src.greyhounds.run_daily` / `python -m src.horses.run_daily` |
| Pipeline completo: coleta, BSPs oficiais, limpeza, Parquet, sinais históricos | `python scripts/run_all_daily.py` |
| Sinais históricos (galgos / cavalos) | `python scripts/greyhounds/generate_greyhound_signals.py` / `python scripts/horses/generate_horse_signals.py` |
| Dicas do dia a partir das estratégias salvas | `python scripts/generate_daily_entries.py --sport greyhounds` |
| Dashboard de galgos (porta 8501) | `python scripts/greyhounds/run_greyhounds_streamlit.py` |
| Dashboard de cavalos (porta 8502) | `python scripts/horses/run_horses_streamlit.py` |
| Dashboard do cliente (porta 8503) | `python scripts/run_dashboard_cliente.py` |
| API do feed de dicas | `python scripts/api_server.py` |
| Painel do histórico de apostas | `cd track_record && npm install && node server.js` |
| Análise estatística | veja [research/REPORT.pt.md](research/REPORT.pt.md#como-reproduzir) |

### Configuração local

Estes arquivos ficam fora do git:

- `config/auth.yaml`: usuários e senhas dos dashboards
  ([streamlit-authenticator](https://github.com/mkhorasani/Streamlit-Authenticator)):

  ```yaml
  credentials:
    usernames:
      seu_usuario:
        name: Seu Nome
        password: "<hash bcrypt da senha>"
  cookie:
    name: sinais_dashboard
    key: "<uma chave aleatória longa>"
    expiry_days: 30
  ```

  Para gerar o hash da senha:
  `python -c "import streamlit_authenticator as s; print(s.Hasher.hash('sua-senha'))"`
- `.env`: `API_FEED_TOKEN=<token>`, o token que protege o feed da API.

## Situação

Projeto encerrado. O robô está desligado e a VPS foi cancelada. O repositório fica como
portfólio e registro do método.

## Licença

[MIT](LICENSE). O código pode ser usado, copiado e modificado, desde que o aviso de copyright seja
mantido. Ele é entregue "como está", sem nenhuma garantia.

As bibliotecas usadas mantêm as próprias licenças. O login dos dashboards usa o
[streamlit-authenticator](https://github.com/mkhorasani/Streamlit-Authenticator), de Mohammad
Khorasani, que tem licença própria.
