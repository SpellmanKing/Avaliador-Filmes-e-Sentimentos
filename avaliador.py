from transformers import pipeline
import torch
import sys

# Dicionário para armazenar o resultado da última avaliação
ultima_avaliacao = None

# Função para exibir a avaliação final com comentários detalhados
def exibir_avaliacao_final(avaliacao):
    """Exibe um resumo completo da avaliação do filme."""
    if not avaliacao or not avaliacao['comentarios']:
        print("\nNenhuma avaliação foi realizada ainda.")
        return

    nome_filme = avaliacao['nome_filme']
    comentarios = avaliacao['comentarios']
    #Contador de Comentários
    contadores = {
        'positive': 0,
        'negative': 0,
        'neutral': 0
    }

    for c in comentarios:
        sentimento = c['sentimento']
        if sentimento in contadores:
            contadores[sentimento] += 1

    total_comentarios = len(comentarios)

    print("\n" + "="*50)
    print(f"RESUMO DA AVALIAÇÃO DO FILME: {nome_filme.upper()}")
    print("="*50)

    print(f"Total de comentários analisados: {total_comentarios}")

    # Verifica se há comentários para evitar a divisão por zero
    if total_comentarios > 0:
        print(f"Comentários positivos: {contadores['positive']} ({contadores['positive']/total_comentarios:.0%})")
        print(f"Comentários negativos: {contadores['negative']} ({contadores['negative']/total_comentarios:.0%})")
        print(f"Comentários neutros: {contadores['neutral']} ({contadores['neutral']/total_comentarios:.0%})")
    else:
        # Se não houver comentários, exibe 0% para todas as categorias
        print(f"Comentários positivos: 0 (0%)")
        print(f"Comentários negativos: 0 (0%)")
        print(f"Comentários neutros: 0 (0%)")

    print("-" * 50)

    # Veredito Geral
    if contadores['positive'] > contadores['negative'] and contadores['positive'] > contadores['neutral']:
        print(f"VEREDITO GERAL: O público tem uma opinião positiva sobre '{nome_filme}'.")
    elif contadores['negative'] > contadores['positive'] and contadores['negative'] > contadores['neutral']:
        print(f"VEREDITO GERAL: A recepção de '{nome_filme}' parece ser predominantemente negativa.")
    elif contadores['neutral'] > contadores['positive'] and contadores['neutral'] > contadores['negative']:
        print(f"VEREDITO GERAL: A opinião sobre '{nome_filme}' é predominantemente neutra.")
    else:
        print(f"VEREDITO GERAL: A opinião sobre '{nome_filme}' está dividida ou houve um empate.")

    print("="*50)

    # Exibir comentários detalhados
    if comentarios:
        print("\nComentários detalhados:")
        for idx, c in enumerate(comentarios, 1):
            print(f"[{idx}] - Sentimento: {c['sentimento']} | Confiança: {c['confianca']:.2f}")
            print(f"    Comentário: {c['texto']}")

    print("\n" + "="*50 + "\n")


def main():
    """Função principal que gerencia o fluxo do programa."""
    global ultima_avaliacao

    # 1. Verificar GPU
    print("Verificando se há GPU disponível...")
    device = 0 if torch.cuda.is_available() else -1
    print(f"Dispositivo de processamento: {'GPU' if device == 0 else 'CPU'}\n")

    # 2. Carregar o modelo de análise de sentimento multilíngue
    print("Carregando o modelo de análise de sentimento multilíngue...")
    try:
        classifier = pipeline(
            'sentiment-analysis',
            model='cardiffnlp/twitter-xlm-roberta-base-sentiment',
            device=device
        )
        print("Modelo multilíngue carregado com sucesso!")
    except Exception as e:
        print(f"\nERRO: Falha ao carregar o modelo de sentimento: {e}")
        print("Verifique sua conexão com a internet ou tente reiniciar o ambiente.")
        sys.exit()

    print("\n--- Analisador de Sentimento de Filmes ---")

    while True:
        print("\nOpções:")
        print("1. Avaliar um novo filme")
        print("2. Ver última avaliação")
        print("3. Sair")

        opcao = input("Escolha uma opção (1, 2 ou 3): ")

        if opcao == '3':
            print("Finalizando o analisador de filmes. Até mais!")
            break

        if opcao == '2':
            exibir_avaliacao_final(ultima_avaliacao)
            continue

        if opcao != '1':
            print("Opção inválida. Por favor, escolha 1, 2 ou 3.")
            continue

        # --- Início do fluxo de avaliação ---
        nome_filme = input("\nQual o nome do filme que você deseja avaliar? ")

        comentarios_para_analisar = []

        print("\nDigite seus comentários sobre o filme. Digite 'fim' para encerrar a avaliação.")

        while True:
            comentario_texto = input(f"\nSeu comentário sobre '{nome_filme}': ")

            if comentario_texto.lower() == 'fim':
                break

            if not comentario_texto.strip():
                print("Comentário vazio. Por favor, digite algo.")
                continue

            comentarios_para_analisar.append(comentario_texto)

        # --- Fim do fluxo de coleta de comentários ---

        if comentarios_para_analisar:
            try:
                # Processamento em lote (melhoria de performance)
                resultados = classifier(comentarios_para_analisar)

                comentarios_analisados = []
                for i, res in enumerate(resultados):
                    comentarios_analisados.append({
                        'texto': comentarios_para_analisar[i],
                        'sentimento': res['label'],
                        'confianca': res['score']
                    })

                ultima_avaliacao = {
                    'nome_filme': nome_filme,
                    'comentarios': comentarios_analisados
                }

                exibir_avaliacao_final(ultima_avaliacao)

            except Exception as e:
                print(f"ERRO ao analisar os comentários: {e}")
                print("Por favor, tente novamente.")
        else:
            print("\nNenhum comentário foi digitado.")
            ultima_avaliacao = None


if __name__ == "__main__":
    main()