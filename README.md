# Analyse de sentiment par aspect sur des critiques de films (Allociné)

Ce projet analyse des critiques de films en français provenant d'Allociné. Pour chaque critique, il trouve les aspects mentionnés (scénario, acteurs, réalisation, musique, image, durée) et le sentiment exprimé pour chacun (positif, négatif, neutre).

Deux méthodes sont comparées : une méthode de base par mots-clés et un LLM local (Ollama). Les résultats sont présentés dans un tableau de bord Streamlit.

## Table des matières

1. [Description du projet](#1-description-du-projet)
2. [Travail réalisé](#2-travail-réalisé)
3. [Technologies et bibliothèques utilisées](#3-technologies-et-bibliothèques-utilisées)
4. [Installation et utilisation](#installation)
5. [Résultats obtenus](#4-résultats-obtenus)
6. [Difficultés rencontrées et solutions apportées](#5-difficultés-rencontrées-et-solutions-apportées)
7. [Répartition du travail](#6-répartition-du-travail)
8. [Limites et pistes d'amélioration](#limites)

## 1. Description du projet

### Objectif

Une note globale (« critique positive » ou « négative ») cache les nuances. Une même personne peut écrire : « le scénario est brillant, les acteurs sont géniaux, mais le dénouement ne m'a pas convaincu ». Le projet extrait donc, pour chaque opinion :

- l'**aspect** concerné (par exemple `acteurs`) ;
- le **sentiment** (`positive`, `negative` ou `neutral`) ;
- la **preuve** (*evidence*) : le morceau de texte qui justifie la réponse.

Cette tâche s'appelle l'analyse de sentiment par aspect (*Aspect-Based Sentiment Analysis*, ABSA).

### Problématique

Comment extraire automatiquement les opinions par aspect, et quelle méthode est la plus fiable : une méthode simple à base de mots-clés, ou un modèle de langage (LLM) ? Pour répondre, trois systèmes sont comparés sur un jeu de référence annoté à la main : les mots-clés, le LLM en *zero-shot* (consignes seulement) et le LLM en *few-shot* (consignes avec exemples).

### Aspects

- `scenario` : histoire, intrigue, script, fin
- `acteurs` : jeu d'acteur, personnages
- `realisation` : mise en scène, rythme, montage
- `musique` : bande originale, chansons
- `image` : photographie, décors, effets spéciaux
- `duree` : longueur du film
- `autre` : autres opinions (annotées mais non évaluées)

### Données

- Source : `tblard/allocine` sur Hugging Face (160 000 critiques d'entraînement, 20 000 de validation, 20 000 de test)
- Échantillon de travail : 300 critiques équilibrées (150 positives, 150 négatives)
- 50 critiques annotées à la main (aspect, sentiment, preuve) pour évaluer les méthodes : 116 annotations au total, dont 101 sur les six aspects évalués (l'aspect `autre` n'est pas évalué)

## 2. Travail réalisé

Ce projet a été réalisé seule. Il est organisé en cinq notebooks, un fichier de fonctions communes et une application Streamlit.

### Notebook 01 : exploration et préparation des données
- Chargement du jeu Allociné, vérification de la qualité (pas de valeur manquante, 539 critiques en double dans l'entraînement).
- Statistiques : classes quasi équilibrées (79 413 négatives, 80 587 positives) ; une critique fait en moyenne 542 caractères (médiane 389, maximum 2 000).
- Création de l'échantillon de 300 critiques (tirage aléatoire reproductible, `random_state=42`) et choix de 50 critiques à annoter.

### Annotation manuelle (jeu de référence)
J'ai lu les 50 critiques et noté chaque opinion sous la forme `review_id, aspect, sentiment, evidence` (fichier `ground_truth_50.csv`). Règles suivies :
- une critique peut avoir plusieurs aspects, et un même aspect peut recevoir deux sentiments différents ;
- la preuve est copiée telle quelle depuis le texte ;
- si une critique est ironique ou ne donne pas d'avis clair, je ne l'annote pas, pour ne pas inventer un sentiment.

### Notebook 02 : méthode de base par mots-clés
- Listes de mots-clés par aspect (10 pour le scénario, 10 pour les acteurs, 7 pour la réalisation, 9 pour la musique, 12 pour l'image, 5 pour la durée).
- Listes de radicaux positifs (38) et négatifs (49) pour décider du sentiment ; sans mot connu, la réponse est `neutral`.

### Notebook 03 : extraction avec un LLM (Ollama)
- Modèle local lancé avec Ollama.
- Une consigne définit chaque aspect et impose des règles : seulement les aspects explicitement mentionnés, une ligne par opinion, preuve = citation exacte, jamais de citation inventée, liste vide s'il n'y a rien.
- Deux expériences : *zero-shot* (103 prédictions) et *few-shot* (134 prédictions).
- Les prédictions sont sauvegardées en CSV (option `FORCE_RERUN`) pour ne pas relancer le modèle, qui est lent.

### Notebook 04 : évaluation et comparaison
- Calcul de la précision, du rappel et du F1-score à deux niveaux : « aspect » seul, puis « aspect + sentiment » (le plus strict).
- Scores par aspect, graphiques de comparaison et analyse des erreurs du meilleur système.

### Notebook 05 : analyse sur les 300 critiques
- Le meilleur mode du LLM est choisi automatiquement d'après le F1 du notebook 04 (ici : zero-shot).
- Les deux méthodes sont appliquées aux 300 critiques (583 prédictions pour les mots-clés, 581 pour le LLM) et les résultats sont regroupés dans `data/dashboard_data.csv`.

### Application Streamlit (`app.py`)
Tableau de bord qui présente les résultats sur les 300 critiques en comparant les critiques positives et négatives (le jeu de données ne contient pas de titres de films). Un onglet « Try a review » permet de tester une critique saisie par l'utilisateur.

## 3. Technologies et bibliothèques utilisées

- **Python 3.10+** (développé avec 3.12)
- **Jupyter Notebook** dans VS Code
- **Hugging Face `datasets`** : chargement du jeu Allociné
- **pandas** et **NumPy** : manipulation des données et calculs
- **Matplotlib** : graphiques des notebooks
- **scikit-learn** : précision, rappel et F1
- **Ollama** : exécution locale du LLM (`llama3.1:8b`)
- **Streamlit** : tableau de bord
- **Git / GitHub** : gestion du dépôt

## Structure du projet

```
absa_utils.py       code commun (nettoyage, baseline, LLM, évaluation)
app.py              tableau de bord Streamlit
requirements.txt
notebooks/          les 5 notebooks
data/               données et résultats
images/             captures d'écran du README
```

## Installation

Il faut Python 3.10 ou plus récent et [Ollama](https://ollama.com).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.1:8b
```

Sur macOS ou Linux, active l'environnement avec `source .venv/bin/activate`.

## Utilisation

Lancer les notebooks dans cet ordre :

1. `01_dataset_exploration` : chargement, nettoyage, échantillonnage, contrôle des annotations
2. `02_baseline_keywords` : méthode par mots-clés
3. `03_llm_extraction_ollama` : extraction par LLM
4. `04_comparison` : précision, rappel, F1, analyse des erreurs
5. `05_full_analysis` : meilleure méthode appliquée aux 300 critiques

Puis démarrer le tableau de bord :

```bash
streamlit run app.py
```

Ollama doit être lancé pour les notebooks LLM et pour l'onglet « Try a review ».

## 4. Résultats obtenus

### Exploration du jeu de données

![Exploration du jeu de données](images/exploration_dataset.png)

*À gauche : répartition des critiques négatives (0) et positives (1). À droite : longueur des critiques en nombre de caractères.*

### Exemple d'annotation manuelle

Extrait de la critique n°1 : *« Un scénario original et brillamment écrit […] deux acteurs géniaux […] Le dénouement ne m'a pas vraiment convaincu […] »*

- scenario, positive : « Un scénario original et brillamment écrit »
- acteurs, positive : « deux acteurs géniaux »
- scenario, negative : « Le dénouement ne m'a pas vraiment convaincu »

Un même aspect (le scénario) reçoit ici un avis positif et un avis négatif dans la même critique.

### Exemple d'exécution du LLM (notebook 03)

```
[{'aspect': 'acteurs', 'sentiment': 'positive',
  'evidence': "L'affrontement entre les deux acteurs géniaux que sont Dujardin et Dupontel est un vrai régal"},
 {'aspect': 'scenario', 'sentiment': 'neutral',
  'evidence': "je ne l'ai peut être pas bien compris"},
 {'aspect': 'duree', 'sentiment': 'neutral',
  'evidence': 'un peu dommage de rester sur cette note'}]
```

Le modèle trouve bien les acteurs, mais se trompe sur la durée : la phrase citée ne parle pas de la longueur du film.

### Comparaison des trois systèmes

Évaluation sur les 50 critiques annotées (101 annotations de référence). Tous les scores sont dans `data/evaluation_results.csv`.

Niveau « aspect » (le bon aspect est-il trouvé ?) :
- Mots-clés : précision 0,810, rappel 0,708, **F1 = 0,756**
- LLM zero-shot : précision 0,621, rappel 0,667, F1 = 0,643
- LLM few-shot : précision 0,496, rappel 0,667, F1 = 0,569

Niveau « aspect + sentiment » (le plus strict) :
- Mots-clés : précision 0,465, rappel 0,465, F1 = 0,465
- LLM zero-shot : précision 0,544, rappel 0,554, **F1 = 0,549**
- LLM few-shot : précision 0,410, rappel 0,545, F1 = 0,468

![Comparaison du F1 par système](images/f1_par_systeme.png)

![F1 par aspect](images/f1_par_aspect.png)

### Ce que montrent les résultats

- Pour **trouver les aspects**, les mots-clés sont les meilleurs : simples mais précis quand le mot-clé est présent. Ils ratent cependant les opinions exprimées avec d'autres mots (rappel de 0,5 sur le scénario).
- Pour **juger le sentiment**, le LLM zero-shot est meilleur (0,549 contre 0,465). Les mots-clés répondent souvent `neutral` (33 fois sur 101) faute de mot connu.
- Le **few-shot est moins bon que le zero-shot** : il produit plus de résultats (134 contre 103) mais beaucoup sont faux, donc la précision baisse, surtout pour l'image.
- Le meilleur système global est donc le **LLM zero-shot**, utilisé pour l'analyse des 300 critiques.

### Analyse des erreurs (LLM zero-shot)

- Faux positifs : scénario 14, réalisation 13, acteurs 10, durée 5, image 3, musique 2.
- Faux négatifs : scénario 15, acteurs 11, réalisation 9, image 5, musique 5, durée 0.
- Dans 8 cas, le bon aspect est trouvé avec le mauvais sentiment (souvent « neutre » alors que l'avis est positif ou négatif).
- La réalisation est l'aspect le plus difficile (F1 de 0,31) : elle est souvent confondue avec le scénario ou l'image.
- Sur les 300 critiques, le LLM détecte la durée 62 fois (dont 45 fois en négatif), ce qui semble trop : cet aspect n'apparaît qu'une fois dans les 50 critiques de référence.

![Tableau de bord, vue d'ensemble](images/dashboard_1.png)

![Tableau de bord, onglet Try a review](images/dashboard_2.png)

## 5. Difficultés rencontrées et solutions apportées

- **Annotation subjective.** Certaines critiques mélangent plusieurs avis ou sont ironiques. Solution : une ligne d'annotation par opinion, et pas d'annotation quand l'avis n'est pas clair.
- **Aspects difficiles à séparer.** La limite entre réalisation, image et scénario est floue. Solution : des règles écrites, reprises dans la consigne du LLM.
- **Opinions hors catégories** (émotion, humour, doublage). Solution : une catégorie `autre`, annotée mais non évaluée pour ne pas fausser les scores.
- **Méthode par mots-clés limitée.** Une même phrase peut être associée à plusieurs aspects, et le sentiment est « neutre » si aucun mot connu n'est trouvé. Solution : enrichir les listes de mots, et garder cette méthode comme point de comparaison simple.
- **LLM lent et parfois peu fiable.** Le modèle tourne sur mon ordinateur et peut inventer des aspects ou des citations. Solution : sauvegarde des prédictions en CSV (`FORCE_RERUN`) et règles strictes dans la consigne.
- **Le few-shot a empiré les résultats.** Solution : mesurer les deux versions et garder la meilleure, choisie automatiquement par le code du notebook 05.
- **Évaluation très stricte.** Une prédiction n'est juste que si la critique, l'aspect et le sentiment sont identiques à la référence. Solution : calculer aussi un score au niveau « aspect » seul pour comprendre où sont les erreurs.
- **Petit jeu de référence.** Avec 50 critiques, certains aspects ont très peu d'exemples (la durée n'apparaît qu'une fois), donc leurs scores ne sont pas fiables.
- **Pas de titres de films dans le jeu de données.** Le tableau de bord compare donc les critiques positives et négatives plutôt que les films.
- **Problèmes pratiques de code.** Le notebook ne trouvait pas toujours le dossier du projet, et les annotations pouvaient être ajoutées deux fois en relançant une cellule. Solutions : détection automatique du dossier, vérification des fichiers et colonnes, suppression des doublons avant l'enregistrement. Les `review_id` des 300 critiques (notebook 05) ne sont pas les mêmes que ceux des 50 critiques annotées : il ne faut pas les mélanger.

## 6. Répartition du travail

Projet réalisé **entièrement par une seule personne** : Malak Gara
J'ai effectué toutes les étapes : exploration des données, choix des échantillons, annotation manuelle, méthode par mots-clés, mise en place du LLM avec Ollama, évaluation, analyse des 300 critiques, tableau de bord Streamlit et rédaction du README.

## Limites

- Seulement 50 critiques annotées, par une seule personne
- Le jeu de données n'a pas de titres de films, donc le tableau de bord compare critiques positives et négatives
- Les résultats du LLM peuvent varier selon le modèle et la consigne
- Les scores par aspect pour la durée ne sont pas significatifs (un seul exemple)

## Pistes d'amélioration

- Combiner les deux méthodes : mots-clés pour les aspects, LLM pour le sentiment
- Tester un modèle plus grand
- Annoter davantage de critiques et faire annoter par une deuxième personne
- Améliorer la détection de la durée

## Auteur

Malak Gara: projet réalisé dans le cadre de AI , 2026.