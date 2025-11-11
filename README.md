# Avaliador de Filmes e Sentimentos ⭐

## Descrição do Projeto
Este projeto em Python implementa um Analisador de Sentimento de Filmes interativo. Ele utiliza a biblioteca Hugging Face transformers para realizar a análise de sentimentos em comentários de usuários sobre um filme específico, fornecendo um resumo detalhado e um veredito geral sobre a recepção do público.

O objetivo é demonstrar o uso de modelos pré-treinados de Processamento de Linguagem Natural (PLN), especificamente o modelo cardiffnlp/twitter-xlm-roberta-base-sentiment, que é multilíngue e capaz de analisar o sentimento em diversos idiomas, incluindo o português.


## ⚙️ Funcionalidades

- Detecção Automática de Dispositivo: Verifica e utiliza GPU (CUDA) se disponível, caso contrário, utiliza a CPU para o processamento do modelo, otimizando a performance.

- Análise de Sentimento: Carrega um modelo robusto da família RoBERTa treinado para análise de sentimento (positivo, negativo, neutro).

- Coleta Interativa de Comentários: Permite ao usuário inserir múltiplos comentários sobre um filme até que a avaliação seja finalizada.

- Exibição de Resultados Detalhados: Apresenta um resumo da avaliação, incluindo a contagem e a porcentagem de cada categoria de sentimento, o veredito geral e a lista detalhada de cada comentário com seu sentimento e pontuação de confiança.

- Histórico Simples: Armazena e permite a visualização da última avaliação realizada.

## 🚀 Como Executar


### Pré-requisitos
Certifique-se de ter o Python instalado (versão 3.6+ é recomendada).

### Instalação de Dependência 
Você precisará das bibliotecas transformers e torch. É recomendado usar um ambiente virtual.

| Bash (Terminal) |
| -------- |
**Instalar PyTorch**
**Se você tiver GPU, use o comando específico da sua plataforma CUDA/driver.**
Para CPU apenas:
**pip install PyTorch**
**Instalar a biblioteca Hugging Faces **transformers**
**pip install transformers**

### Execução do Script

Salve o código como, por exemplo, analisador_sentimento.py e execute-o via terminal:

| Bash (Terminal) |
| -------- |
| python analisador_sentimento.py    |


O programa irá iniciar e guiar você através de um menu interativo.

## 🛠️ Tecnologias Utilizadas

- Python: Linguagem de programação principal.

- transformers (Hugging Face): Biblioteca para download e uso do modelo de PLN.

- torch (PyTorch): Framework de Deep Learning utilizado pelo backend do modelo.

- Modelo de Sentimento: cardiffnlp/twitter-xlm-roberta-base-sentiment - Um modelo multilíngue robusto.


## 🤝 Contribuições

Sinta-se à vontade para sugerir melhorias, como:

- Adicionar a capacidade de salvar e carregar avaliações anteriores.

- Integrar a coleta de comentários de fontes externas (APIs de cinema, redes sociais, etc.).

- Aprimorar a interface de usuário (UI).


## Licença
Este projeto está sob a licença MIT. 


## Idealizador do Projeto

[SpellmanKing](https://www.linkedin.com/in/c-spellmank)
