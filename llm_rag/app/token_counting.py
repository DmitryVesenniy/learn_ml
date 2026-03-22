from langchain_text_splitters import RecursiveCharacterTextSplitter


def main():
    text = open("data/sample.txt", "r", encoding="utf-8").read()
    # sample.txt ~10k символов
    splitterA = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splitterB = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    chunksA = splitterA.split_text(text)
    chunksB = splitterB.split_text(text)
    print(f"Конфигурация A: {len(chunksA)} чанков, суммарно символов = {sum(len(c) for c in chunksA)}")
    print(f"Конфигурация B: {len(chunksB)} чанков, суммарно символов = {sum(len(c) for c in chunksB)}")
    # Посчитаем, если берем top-3 chunks для ответа:
    k = 3
    top3A = chunksA[:k]
    top3B = chunksB[:k]
    print(f"A: символов в top-{k} контексте ~ {sum(len(c) for c in top3A)}")
    print(f"B: символов в top-{k} контексте ~ {sum(len(c) for c in top3B)}")


if __name__ == "__main__":
    main()

    # Конфигурация A: 25 чанков, суммарно символов = 10600
    # Конфигурация B: 14 чанков, суммарно символов = 10500
    # A: символов в top-3 контексте ~ 1500
    # B: символов в top-3 контексте ~ 3000