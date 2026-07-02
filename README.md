aya elhafiani

# LangChain Agentic Chef Personal

Ce TP porte sur la conception d'un agent culinaire intelligent capable de :

- recevoir la liste des ingrédients disponibles chez l'utilisateur,
- mémoriser ses préférences et contraintes alimentaires au fil des échanges,
- exploiter une base de connaissances locale (RAG) pour retrouver des recettes et astuces de cuisine pertinentes,
- suggérer un ou plusieurs plats adaptés aux ingrédients à disposition.

## Lancement de l'agent

```bash
python3 main.py
```

Ou, avec `uv` :

```bash
uv run python main.py
```

Exemple de requête :

```text
J'ai des tomates, des œufs et du fromage. Je préfère les plats rapides.
```

Les préférences et informations fournies par l'utilisateur sont sauvegardées dans `chef_memory.json`, ce qui permet à l'agent de s'en souvenir lors des sessions suivantes.

## Structure du projet

- `chef_agent.py` : contient la logique principale de l'agent (mémoire, recherche locale, raisonnement).
- `main.py` : point d'entrée de l'application en ligne de commande.
- `agent.ipynb` : notebook illustrant le fonctionnement de l'agent.
