from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

# Mots vides à ignorer lors de l'analyse des phrases de l'utilisateur
STOPWORDS = {
    "a",
    "ai",
    "ai",
    "avec",
    "de",
    "des",
    "du",
    "et",
    "dans",
    "le",
    "la",
    "les",
    "un",
    "une",
    "mon",
    "ma",
    "mes",
    "ton",
    "ta",
    "tes",
    "son",
    "sa",
    "ses",
    "ce",
    "cet",
    "cette",
    "ces",
    "pour",
    "sur",
    "sans",
    "plus",
    "moins",
    "peu",
    "beaucoup",
    "très",
    "tres",
    "j",
    "je",
    "tu",
    "il",
    "elle",
    "on",
    "nous",
    "vous",
    "ils",
    "elles",
    "dans",
    "au",
    "aux",
    "frigo",
    "refrigerateur",
    "réfrigérateur",
    "dispo",
    "disponible",
    "disponibles",
    "ingredients",
    "ingrédients",
    "ai",
    "avoir",
    "reste",
    "restent",
    "restee",
    "restees",
    "voici",
    "voila",
    "voilà",
    "plutot",
    "plutôt",
}


def _strip_accents(text: str) -> str:
    # Retire les accents pour faciliter les comparaisons de chaînes
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def normalize(text: str) -> str:
    # Passe le texte en minuscules, sans accents, avec apostrophe standard
    return _strip_accents(text).lower().replace("’", "'")


def tokenize(text: str) -> list[str]:
    # Découpe le texte en mots utiles (hors stopwords)
    cleaned = normalize(text)
    tokens = re.findall(r"[a-z]+", cleaned)
    return [token for token in tokens if token not in STOPWORDS]


def unique(sequence: Iterable[str]) -> list[str]:
    # Supprime les doublons tout en conservant l'ordre d'apparition
    seen: set[str] = set()
    result: list[str] = []
    for item in sequence:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def split_phrases(text: str) -> list[str]:
    # Sépare une phrase en plusieurs éléments (listes d'ingrédients, etc.)
    cleaned = normalize(text)
    cleaned = re.sub(r"(?<=\b\w)\s+(?:et|ou)\s+", ", ", cleaned)
    cleaned = re.sub(r"[;|/]", ",", cleaned)
    parts = [part.strip(" .,:") for part in cleaned.split(",")]
    return [part for part in parts if part]


def extract_after_markers(text: str, markers: list[str]) -> list[str]:
    # Récupère les segments de texte situés après certains mots-clés
    cleaned = normalize(text)
    found: list[str] = []
    for marker in markers:
        pattern = rf"{marker}\s+([^.;!\n]+)"
        for match in re.finditer(pattern, cleaned):
            found.extend(split_phrases(match.group(1)))
    return found


@dataclass
class Recipe:
    # Représente une recette avec ses ingrédients, étapes et méta-infos
    name: str
    ingredients: list[str]
    steps: list[str]
    cuisine: str
    tags: list[str] = field(default_factory=list)
    technique_note: str = ""

    def keyword_set(self) -> set[str]:
        # Construit l'ensemble des mots-clés associés à la recette
        parts = [self.name, self.cuisine, self.technique_note, *self.tags, *self.ingredients, *self.steps]
        keywords: set[str] = set()
        for part in parts:
            keywords.update(tokenize(part))
        return keywords


@dataclass
class SearchResult:
    # Résultat de recherche: une recette associée à un score de pertinence
    recipe: Recipe
    score: float
    matched_ingredients: list[str]
    missing_ingredients: list[str]
    explanation: str
    technique_note: str


class MemoryStore:
    # Gère la persistance des préférences et de l'historique utilisateur
    def __init__(self, path: Path):
        self.path = path
        self.data = self._load()

    def _default_data(self) -> dict:
        return {
            "profile": {
                "dietary": [],
                "likes": [],
                "dislikes": [],
                "allergies": [],
                "notes": [],
            },
            "last_ingredients": [],
            "history": [],
        }

    def _load(self) -> dict:
        # Charge la mémoire depuis le disque, ou repart d'une base vide
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return self._default_data()
        return self._default_data()

    def save(self) -> None:
        # Écrit la mémoire courante sur le disque au format JSON
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")

    def add_history(self, user_message: str, assistant_message: str) -> None:
        # Ajoute un échange à l'historique, limité aux 20 derniers
        self.data.setdefault("history", []).append(
            {
                "user": user_message,
                "assistant": assistant_message,
            }
        )
        self.data["history"] = self.data["history"][-20:]
        self.save()

    def set_last_ingredients(self, ingredients: list[str]) -> None:
        # Mémorise la dernière liste d'ingrédients fournie
        self.data["last_ingredients"] = unique(ingredients)
        self.save()

    def update_preferences(self, user_message: str) -> dict:
        # Analyse le message pour détecter régimes, allergies, goûts, etc.
        profile = self.data.setdefault("profile", self._default_data()["profile"])
        normalized = normalize(user_message)

        if re.search(r"\b(v[eé]g[eé]tarien|vegetarien|vegetarienne)\b", normalized):
            if "vegetarien" not in profile["dietary"]:
                profile["dietary"].append("vegetarien")
        if re.search(r"\bvegan|vegane|v[eé]gane\b", normalized):
            if "vegan" not in profile["dietary"]:
                profile["dietary"].append("vegan")
        if re.search(r"\bsans gluten\b", normalized):
            if "sans gluten" not in profile["dietary"]:
                profile["dietary"].append("sans gluten")
        if re.search(r"\bsans lactose\b", normalized):
            if "sans lactose" not in profile["dietary"]:
                profile["dietary"].append("sans lactose")

        allergy_matches = re.findall(r"\ballergi(?:que|e)\s+(?:au|a|aux)?\s*([^.;!\n]+)", normalized)
        for phrase in allergy_matches:
            for token in tokenize(phrase):
                if token and token not in profile["allergies"]:
                    profile["allergies"].append(token)

        for phrase in extract_after_markers(
            user_message,
            [r"j'aime", r"je prefere", r"je préfère", r"j'adore", r"je kiffe"],
        ):
            for token in tokenize(phrase):
                if token and token not in profile["likes"]:
                    profile["likes"].append(token)

        for phrase in extract_after_markers(
            user_message,
            [r"je n'aime pas", r"je deteste", r"je déteste", r"je refuse", r"pas de", r"sans"],
        ):
            for token in tokenize(phrase):
                if token and token not in profile["dislikes"]:
                    profile["dislikes"].append(token)

        if "rapide" in normalized or "vite" in normalized:
            if "rapide" not in profile["notes"]:
                profile["notes"].append("rapide")
        if "econome" in normalized or "économe" in normalized:
            if "econome" not in profile["notes"]:
                profile["notes"].append("econome")

        self.save()
        return profile


class LocalKnowledgeBase:
    # Base de connaissances locale: recettes et astuces (type RAG simplifié)
    def __init__(self):
        self.recipes = self._build_recipes()
        self.snippets = self._build_snippets()

    def _build_recipes(self) -> list[Recipe]:
        # Jeu de recettes de référence utilisé pour les suggestions
        return [
            Recipe(
                name="Omelette aux légumes",
                cuisine="française",
                ingredients=["oeufs", "tomate", "oignon", "courgette", "fromage", "huile d'olive"],
                steps=[
                    "Battre les oeufs avec sel et poivre.",
                    "Faire revenir les légumes puis verser les oeufs.",
                    "Ajouter le fromage et servir avec une salade.",
                ],
                tags=["rapide", "anti-gaspi"],
                technique_note="Cuire d'abord les légumes pour éviter qu'ils rendent trop d'eau.",
            ),
            Recipe(
                name="Pâtes aglio e olio",
                cuisine="italienne",
                ingredients=["pâtes", "ail", "huile d'olive", "piment", "persil"],
                steps=[
                    "Cuire les pâtes al dente.",
                    "Faire infuser l'ail et le piment dans l'huile.",
                    "Mélanger avec un peu d'eau de cuisson et du persil.",
                ],
                tags=["rapide", "économique"],
                technique_note="L'eau de cuisson lie la sauce sans ajouter de crème.",
            ),
            Recipe(
                name="Riz sauté aux légumes",
                cuisine="asiatique",
                ingredients=["riz", "oeuf", "carotte", "petits pois", "oignon", "sauce soja"],
                steps=[
                    "Utiliser de préférence du riz froid.",
                    "Saisir les légumes, ajouter le riz puis la sauce soja.",
                    "Terminer avec l'oeuf brouillé.",
                ],
                tags=["rapide", "anti-gaspi"],
                technique_note="Le riz froid évite un résultat collant et donne une meilleure texture.",
            ),
            Recipe(
                name="Salade de pois chiches méditerranéenne",
                cuisine="méditerranéenne",
                ingredients=["pois chiches", "tomate", "concombre", "oignon rouge", "feta", "citron"],
                steps=[
                    "Rincer les pois chiches.",
                    "Couper les légumes et mélanger avec la feta.",
                    "Assaisonner avec citron, huile d'olive et herbes.",
                ],
                tags=["sans cuisson", "vegetarien"],
                technique_note="L'acidité du citron relève les légumineuses et équilibre la richesse de la feta.",
            ),
            Recipe(
                name="Curry de lentilles corail",
                cuisine="indienne",
                ingredients=["lentilles corail", "oignon", "ail", "carotte", "lait de coco", "curry"],
                steps=[
                    "Faire revenir oignon, ail et curry.",
                    "Ajouter les lentilles, la carotte et le lait de coco.",
                    "Laisser mijoter jusqu'à texture crémeuse.",
                ],
                tags=["vegetarien", "réconfortant"],
                technique_note="Faire revenir les épices dans l'huile avant d'ajouter le liquide développe plus d'arômes.",
            ),
            Recipe(
                name="Soupe tomate et lentilles",
                cuisine="maison",
                ingredients=["tomate", "lentilles", "oignon", "carotte", "bouillon"],
                steps=[
                    "Faire suer l'oignon et la carotte.",
                    "Ajouter tomates, lentilles et bouillon.",
                    "Mixer partiellement pour garder de la texture.",
                ],
                tags=["économique", "réconfortant"],
                technique_note="Mixer seulement une partie de la soupe conserve du corps tout en l'épaississant.",
            ),
            Recipe(
                name="Poulet citron et herbes",
                cuisine="familiale",
                ingredients=["poulet", "citron", "ail", "thym", "huile d'olive"],
                steps=[
                    "Mariner le poulet avec citron, ail et herbes.",
                    "Saisir puis terminer la cuisson à feu doux.",
                    "Servir avec du riz ou des légumes rôtis.",
                ],
                tags=["simple", "protéiné"],
                technique_note="Une marinade courte suffit si la viande est coupée en morceaux.",
            ),
            Recipe(
                name="Tartines avocat et oeuf",
                cuisine="brunch",
                ingredients=["pain", "avocat", "oeuf", "citron", "sel", "poivre"],
                steps=[
                    "Écraser l'avocat avec citron, sel et poivre.",
                    "Toaster le pain et cuire l'oeuf à votre goût.",
                    "Assembler juste avant de servir.",
                ],
                tags=["rapide", "brunch"],
                technique_note="Le citron ralentit l'oxydation de l'avocat et garde la couleur plus longtemps.",
            ),
        ]

    def _build_snippets(self) -> list[dict]:
        # Astuces culinaires courtes utilisées comme complément aux recettes
        return [
            {
                "title": "Sauce sans crème",
                "keywords": ["creme", "crème", "pates", "pâtes", "sauce"],
                "text": "L'eau de cuisson des pâtes aide à émulsionner l'huile et donne une sauce plus soyeuse.",
            },
            {
                "title": "Légumes rôtis",
                "keywords": ["legumes", "légumes", "four", "rôti", "rotir"],
                "text": "Des légumes coupés en morceaux réguliers rôtissent mieux si le four est bien préchauffé à 200°C ou plus.",
            },
            {
                "title": "Riz sauté",
                "keywords": ["riz", "saute", "sauté", "wok"],
                "text": "Le riz cuit et refroidi absorbe moins d'humidité, ce qui évite une texture pâteuse au wok.",
            },
            {
                "title": "Légumineuses",
                "keywords": ["pois chiches", "lentilles", "legumineuses", "légumineuses"],
                "text": "Le citron, les herbes fraîches et les épices douces équilibrent très bien les légumineuses.",
            },
            {
                "title": "Arômes du curry",
                "keywords": ["curry", "epices", "épices", "coco"],
                "text": "Faire revenir les épices dans l'huile 30 secondes réveille leurs arômes avant d'ajouter le liquide.",
            },
        ]

    def search_recipes(self, ingredients: list[str], profile: dict | None = None, limit: int = 3) -> list[SearchResult]:
        # Calcule un score de pertinence par recette et renvoie les meilleures
        profile = profile or {}
        ingredient_tokens = set(tokenize(", ".join(ingredients)))
        if not ingredient_tokens and ingredients:
            ingredient_tokens = {normalize(item) for item in ingredients}

        dislikes = set(profile.get("dislikes", []))
        allergies = set(profile.get("allergies", []))
        likes = set(profile.get("likes", []))
        dietary = set(profile.get("dietary", []))
        results: list[SearchResult] = []

        for recipe in self.recipes:
            recipe_tokens = recipe.keyword_set()
            recipe_ingredient_tokens = set(tokenize(" ".join(recipe.ingredients)))
            matched = [ingredient for ingredient in recipe.ingredients if set(tokenize(ingredient)).issubset(ingredient_tokens)]
            missing = [ingredient for ingredient in recipe.ingredients if ingredient not in matched]

            if recipe.name == "Poulet citron et herbes" and ("vegetarien" in dietary or "vegan" in dietary):
                continue
            if "poulet" in dislikes or "viande" in dislikes:
                if "poulet" in recipe_tokens:
                    continue
            if allergies and any(item in recipe_tokens or item in recipe_ingredient_tokens for item in allergies):
                continue

            coverage = len(matched) / max(1, len(recipe.ingredients))
            preference_bonus = 0.0
            if any(item in recipe_tokens for item in likes):
                preference_bonus += 0.2
            if "rapide" in profile.get("notes", []) and "rapide" in recipe.tags:
                preference_bonus += 0.15
            if any(tag in dietary for tag in recipe.tags):
                preference_bonus += 0.2
            penalty = 0.0
            if any(item in recipe_tokens for item in dislikes):
                penalty += 0.5

            score = coverage + preference_bonus - penalty
            explanation = self._explain(recipe, matched, missing, profile)
            technique_note = self._retrieve_snippet(recipe, ingredient_tokens)
            results.append(
                SearchResult(
                    recipe=recipe,
                    score=score,
                    matched_ingredients=matched,
                    missing_ingredients=missing,
                    explanation=explanation,
                    technique_note=technique_note,
                )
            )

        results.sort(key=lambda item: item.score, reverse=True)
        return results[:limit]

    def _explain(self, recipe: Recipe, matched: list[str], missing: list[str], profile: dict) -> str:
        # Construit une explication lisible justifiant la suggestion
        parts: list[str] = []
        if matched:
            parts.append(f"ingrédients déjà présents: {', '.join(matched[:5])}")
        if missing and len(missing) <= 4:
            parts.append(f"il manque surtout: {', '.join(missing)}")
        if "rapide" in profile.get("notes", []) and "rapide" in recipe.tags:
            parts.append("correspond à votre préférence pour un plat rapide")
        if any(tag in profile.get("dietary", []) for tag in recipe.tags):
            parts.append("respecte votre contrainte alimentaire")
        return "; ".join(parts) if parts else "proposition équilibrée avec les ingrédients disponibles"

    def _retrieve_snippet(self, recipe: Recipe, ingredient_tokens: set[str]) -> str:
        # Sélectionne l'astuce (technique note ou snippet) la plus pertinente
        query_tokens = ingredient_tokens | set(tokenize(" ".join(recipe.ingredients))) | set(tokenize(" ".join(recipe.tags)))
        candidates = [(recipe.technique_note, len(query_tokens & set(tokenize(recipe.technique_note))))]
        for snippet in self.snippets:
            keywords = set(tokenize(" ".join(snippet["keywords"])))
            candidates.append((snippet["text"], len(query_tokens & keywords)))
        candidates.sort(key=lambda item: item[1], reverse=True)
        return candidates[0][0] if candidates else recipe.technique_note


class ChefAgent:
    # Agent principal: orchestre mémoire, extraction d'ingrédients et recherche
    def __init__(self, memory_path: Path | str = "chef_memory.json"):
        self.memory = MemoryStore(Path(memory_path))
        self.kb = LocalKnowledgeBase()

    def extract_ingredients(self, user_message: str) -> list[str]:
        # Isole la partie du message correspondant aux ingrédients cités
        normalized = normalize(user_message)
        split_markers = [
            r"\bje prefere\b",
            r"\bje préfère\b",
            r"\bj'aime\b",
            r"\bj adore\b",
            r"\bj'adore\b",
            r"\bje n'aime pas\b",
            r"\ballergique\b",
            r"\ballergie\b",
            r"\bsans\b",
            r"\bpas de\b",
        ]
        ingredient_section = normalized
        for marker in split_markers:
            parts = re.split(marker, ingredient_section, maxsplit=1)
            if len(parts) > 1:
                ingredient_section = parts[0]
                break
        ingredient_section = re.sub(
            r"^(?:bonjour|salut|hello|je suis|j'ai|j ai|j ai des|j'ai des|voici|voila|voilà|dans mon frigo|dans le frigo)\s*[:,-]?\s*",
            "",
            ingredient_section,
        )
        chunks = split_phrases(ingredient_section)
        ingredients = []
        for chunk in chunks:
            tokens = tokenize(chunk)
            if not tokens:
                continue
            candidate = " ".join(tokens)
            if len(candidate) >= 2 and candidate not in STOPWORDS:
                ingredients.append(candidate)
        if not ingredients:
            ingredient_block = extract_after_markers(
                user_message,
                [r"j'ai", r"j ai", r"il y a", r"voici", r"voila", r"voilà", r"dans mon frigo", r"dans le frigo"],
            )
            for block in ingredient_block:
                ingredients.extend([" ".join(tokenize(part)) for part in split_phrases(block) if tokenize(part)])
        ingredients = [item for item in unique(ingredients) if item and item not in {"je", "j", "ai"}]
        return ingredients

    def respond(self, user_message: str) -> str:
        # Point d'entrée principal: met à jour la mémoire et renvoie une réponse
        profile = self.memory.update_preferences(user_message)
        ingredients = self.extract_ingredients(user_message)
        if ingredients:
            self.memory.set_last_ingredients(ingredients)
        elif self.memory.data.get("last_ingredients"):
            ingredients = list(self.memory.data["last_ingredients"])

        if not ingredients:
            return "Merci de m'indiquer vos ingrédients disponibles, par exemple: 'tomates, oeufs, fromage et riz'."

        suggestions = self.kb.search_recipes(ingredients, profile=profile, limit=3)
        if not suggestions:
            return "Aucun plat convaincant trouvé avec ces ingrédients. Ajoutez 1 ou 2 ingrédients supplémentaires."

        lines = ["Quelques idées de plats adaptées à vos ingrédients:"]
        for idx, suggestion in enumerate(suggestions, start=1):
            recipe = suggestion.recipe
            lines.append(f"{idx}. {recipe.name} ({recipe.cuisine})")
            if suggestion.matched_ingredients:
                lines.append(f"   - Ingrédients trouvés: {', '.join(suggestion.matched_ingredients[:6])}")
            if suggestion.missing_ingredients:
                lines.append(f"   - À compléter: {', '.join(suggestion.missing_ingredients[:4])}")
            lines.append(f"   - Pourquoi ce choix: {suggestion.explanation}.")
            lines.append(f"   - Astuce du chef: {suggestion.technique_note}")
            lines.append(f"   - Étapes de préparation: {' | '.join(recipe.steps)}")
        response = "\n".join(lines)
        self.memory.add_history(user_message, response)
        return response


def build_default_agent() -> ChefAgent:
    # Fabrique un agent avec les paramètres par défaut
    return ChefAgent()


def run_cli() -> None:
    # Boucle interactive en ligne de commande
    agent = build_default_agent()
    print("Bienvenue sur votre assistant cuisine. Indiquez vos ingrédients et, si besoin, vos préférences.")
    print("Exemple: 'tomates, oeufs, fromage. Je préfère les plats rapides.'")
    while True:
        try:
            user_message = input("\nVous> ").strip()
        except EOFError:
            break
        if not user_message:
            break
        if normalize(user_message) in {"quit", "exit", "q"}:
            break
        print("\nAssistant>")
        print(agent.respond(user_message))


if __name__ == "__main__":
    run_cli()