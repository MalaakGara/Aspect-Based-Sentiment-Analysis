# Analyse de sentiment par aspect sur des critiques de films (Allociné)

## 1. Description du projet

### Objectif

Ce projet analyse des critiques de films écrites en français. Au lieu de dire seulement « cette critique est positive ou négative », je cherche à savoir **de quoi** parle le spectateur (le scénario, les acteurs, la réalisation, la musique, l'image, la durée) et **ce qu'il en pense** pour chacun de ces points. Cette tâche s'appelle l'analyse de sentiment par aspect (en anglais *Aspect-Based Sentiment Analysis*, ABSA).

Pour chaque opinion trouvée, le programme doit donner trois informations :
- l'**aspect** concerné (par exemple `acteurs`) ;
- le **sentiment** (`positive`, `negative` ou `neutral`) ;
- la **preuve** (*evidence*) : la phrase ou le morceau de phrase du texte qui justifie la réponse.

### Problématique

Une critique est rarement 100 % positive ou 100 % négative. Par exemple, une personne peut écrire « le scénario est brillant, les acteurs sont géniaux, mais le dénouement ne m'a pas convaincu ». Une simple note globale cache ces nuances.



La question du projet est donc : **comment extraire automatiquement les opinions par aspect, et quelle méthode est la plus fiable : une méthode simple à base de mots-clés, ou un modèle de langage (LLM) ?**

Pour répondre, j'ai comparé trois systèmes sur un jeu de référence que j'ai annoté moi-même :
1. une méthode de base avec des listes de mots-clés (*baseline*) ;
2. un LLM utilisé « tel quel » avec des consignes (*zero-shot*) ;
3. le même LLM avec des exemples dans la consigne (*few-shot*).

## 2. Travail réalisé

J'ai réalisé ce projet seule. Le travail est organisé en cinq notebooks Jupyter, qui se suivent dans l'ordre.

### Notebook 01 : exploration du jeu de données
- Chargement du jeu de données **Allociné** (Hugging Face, `tblard/allocine`) : 160 000 critiques pour l'entraînement, 20 000 pour la validation, 20 000 pour le test. Chaque critique a un texte (`review`) et un label (0 = négatif, 1 = positif).
- Vérifications de qualité : pas de valeur manquante, mais **539 critiques en double**.
- Statistiques : le jeu est quasi équilibré (79 413 critiques négatives contre 80 587 positives). Une critique fait en moyenne 542 caractères (médiane : 389, maximum : 2 000).
- Création d'un **échantillon de 300 critiques** (150 positives et 150 négatives, tirées au hasard avec `random_state=42`).
- Choix de **50 critiques** dans cet échantillon pour l'annotation manuelle.

### Création du jeu de référence (annotation manuelle)
J'ai lu les 50 critiques et j'ai noté à la main chaque opinion sous la forme `review_id, aspect, sentiment, evidence`. Ce fichier (`ground_truth_50.csv`) sert de « bonne réponse » pour évaluer les systèmes. Il contient **101 annotations** sur 6 aspects : `scenario`, `acteurs`, `realisation`, `musique`, `image`, `duree`.

Règles que j'ai suivies :
- une même critique peut avoir plusieurs aspects, et un même aspect peut avoir deux sentiments différents (exemple : un scénario « original » mais un dénouement « pas convaincant ») ;
- le texte de la preuve est copié tel quel dans la critique ;
- si une critique est ironique ou ne donne aucun avis clair sur un aspect, je ne l'annote pas, pour ne pas inventer un sentiment.

### Notebook 02 : méthode de base par mots-clés
- Pour chaque aspect, j'ai écrit une liste de mots-clés (10 pour le scénario, 10 pour les acteurs, 7 pour la réalisation, 9 pour la musique, 12 pour l'image, 5 pour la durée).
- Pour le sentiment, j'ai utilisé des listes de radicaux de mots positifs (38) et négatifs (49).
- Le programme repère un mot-clé d'aspect dans une phrase, puis regarde les mots positifs ou négatifs de cette phrase pour décider du sentiment. S'il n'en trouve pas, il répond `neutral`.
- Cette méthode produit 101 prédictions sur les 50 critiques.

### Notebook 03 : extraction avec un LLM (Ollama)
- Utilisation du modèle **llama3.2:3b** en local avec **Ollama** (un petit modèle qui tourne sur un ordinateur personnel).
- Écriture d'une consigne (*prompt*) qui définit chaque aspect et impose des règles : n'extraire que les aspects explicitement mentionnés, une ligne par opinion, la preuve doit être une citation exacte, ne jamais inventer de citation, et renvoyer une liste vide si rien ne correspond.
- Deux expériences :
  - **zero-shot** : le modèle reçoit seulement la consigne (103 prédictions) ;
  - **few-shot** : on ajoute des exemples dans la consigne (134 prédictions).
- Les prédictions sont sauvegardées dans des fichiers CSV. Une option `FORCE_RERUN` permet de ne relancer le modèle (lent) que si on le décide.

### Notebook 04 : évaluation et comparaison
- Comparaison des trois systèmes avec la **précision**, le **rappel** et le **F1-score**, à deux niveaux :
  - niveau « aspect » : le système a-t-il trouvé le bon aspect dans la bonne critique ?
  - niveau « aspect + sentiment » : a-t-il trouvé le bon aspect **et** le bon sentiment ? C'est le plus strict.
- Résultats détaillés par aspect, graphiques de comparaison, et **analyse des erreurs** du meilleur système.

### Notebook 05 : analyse sur les 300 critiques
- Le meilleur mode de LLM est choisi automatiquement d'après le F1 du notebook 04 (ici : zero-shot).
- Les deux méthodes (mots-clés et LLM) sont appliquées aux 300 critiques : 583 prédictions pour les mots-clés, 581 pour le LLM.
- Les résultats sont regroupés dans `dashboard_data.csv` (avec le groupe « critiques positives » ou « négatives »), prêt à être utilisé pour un tableau de bord.

### Organisation des fichiers
- `notebooks/` : les 5 notebooks (`01_dataset_exploration`, `02_baseline_keywords`, `03_llm_extraction_ollama`, `04_comparison`, `05_full_analysis`)
- `absa_utils.py` : fonctions communes (mots-clés, consigne du LLM, extraction, évaluation)
- `data/` : échantillon de 300 critiques, 50 critiques à annoter, jeu de référence, prédictions de chaque système, résultats d'évaluation, données du tableau de bord

## 3. Technologies et bibliothèques utilisées

- **Python 3.12** : langage du projet
- **Jupyter Notebook** (dans VS Code) : pour exécuter et documenter chaque étape
- **Hugging Face `datasets`** : chargement du jeu de données Allociné
- **pandas** : manipulation des tableaux de données et des fichiers CSV
- **NumPy** : calculs numériques
- **Matplotlib** : graphiques
- **scikit-learn** : calcul de la précision, du rappel et du F1-score
- **Ollama** avec le modèle **llama3.2:3b** : LLM exécuté en local
- **Git / GitHub** : gestion du dépôt

## 4. Résultats obtenus

### 4.1 Exploration du jeu de données

```
DatasetDict({
    train:      Dataset({ features: ['review','label'], num_rows: 160000 })
    validation: Dataset({ features: ['review','label'], num_rows: 20000  })
    test:       Dataset({ features: ['review','label'], num_rows: 20000  })
})
Label distribution:  0 -> 79413   1 -> 80587
Duplicated reviews: 539
```

> ** [capture d'ecran 1 : graphique « Distribution of Sentiments in Allociné Dataset » a gauche et histogramme « Distribution of Review Lengths »  à droite du notebook 01 placées dans le dossier images ]

### 4.2 Exemple d'annotation manuelle

Extrait de la critique n°1 : *« Un scénario original et brillamment écrit […] deux acteurs géniaux […] Le dénouement ne m'a pas vraiment convaincu […] »*

Annotations correspondantes :
- scenario, positive : « Un scénario original et brillamment écrit »
- acteurs, positive : « deux acteurs géniaux »
- scenario, negative : « Le dénouement ne m'a pas vraiment convaincu »

On voit qu'un même aspect (le scénario) peut recevoir un avis positif et un avis négatif dans la même critique.

### 4.3 Exemple d'exécution du LLM (test sur la critique n°1)

```
[{'aspect': 'acteurs', 'sentiment': 'positive',
  'evidence': "L'affrontement entre les deux acteurs géniaux que sont Dujardin et Dupontel est un vrai régal"},
 {'aspect': 'scenario', 'sentiment': 'neutral',
  'evidence': "je ne l'ai peut être pas bien compris"},
 {'aspect': 'duree', 'sentiment': 'neutral',
  'evidence': 'un peu dommage de rester sur cette note'}]
```

Le modèle trouve bien les acteurs, mais il se trompe sur la durée : la phrase citée ne parle pas de la longueur du film.

> **[Capture d'écran 2 : cellule « Quick test » du notebook 03]**

### 4.4 Comparaison des trois systèmes (50 critiques, 101 annotations de référence)

Niveau « aspect » (le bon aspect a-t-il été trouvé ?) :
- Mots-clés : précision 0,810, rappel 0,708, **F1 = 0,756**
- LLM zero-shot : précision 0,621, rappel 0,667, F1 = 0,643
- LLM few-shot : précision 0,496, rappel 0,667, F1 = 0,569

Niveau « aspect + sentiment » (le plus strict) :
- Mots-clés : précision 0,465, rappel 0,465, F1 = 0,465
- LLM zero-shot : précision 0,544, rappel 0,554, **F1 = 0,549**
- LLM few-shot : précision 0,410, rappel 0,545, F1 = 0,468

> **[Capture d'écran 4 : graphique « Overall F1 by system » du notebook 04]**
> **[Capture d'écran 5 : graphique « F1 per aspect » du notebook 04]**

### 4.5 Ce que montrent les résultats

- **Pour trouver les aspects**, la méthode par mots-clés est la meilleure. Elle est simple, mais très précise quand le mot-clé est présent. Son défaut : elle rate des opinions exprimées avec d'autres mots (rappel de 0,5 seulement sur le scénario).
- **Pour comprendre le sentiment**, le LLM zero-shot est meilleur (F1 de 0,549 contre 0,465). Il comprend mieux le sens des phrases. La méthode par mots-clés répond souvent `neutral` (33 fois sur 101) faute de mot positif ou négatif connu.
- **Le few-shot est moins bon que le zero-shot.** Avec des exemples, le modèle produit plus de résultats (134 contre 103) mais beaucoup sont faux, donc la précision baisse (surtout pour l'image).
- **Le meilleur système global est le LLM zero-shot**, qui a donc été utilisé pour l'analyse des 300 critiques.

### 4.6 Analyse des erreurs du LLM zero-shot

- Faux positifs (aspects trouvés à tort) : scénario 14, réalisation 13, acteurs 10, durée 5, image 3, musique 2.
- Faux négatifs (aspects oubliés) : scénario 15, acteurs 11, réalisation 9, image 5, musique 5, durée 0.
- Dans 8 cas, le bon aspect est trouvé mais avec le mauvais sentiment. Souvent le modèle répond « neutre » alors que l'avis est positif ou négatif (exemple : critique 49, scénario).
- La **réalisation** est l'aspect le plus difficile (F1 de 0,31), car il est souvent confondu avec le scénario ou l'image.
- Sur les 300 critiques, le LLM détecte la **durée** 62 fois, dont 45 fois en négatif. C'est probablement trop : sur les 50 critiques de référence, la durée n'apparaît qu'une seule fois. Il faut donc se méfier de cet aspect.

> **[Capture d'écran 6 : tableau des erreurs (faux positifs / faux négatifs) du notebook 04]**
> **[Capture d'écran 7 : tableau final par méthode et par aspect du notebook 05]**

## 5. Difficultés rencontrées et solutions apportées

- **Annotation subjective.** Certaines critiques mélangent plusieurs avis, sont ironiques ou ne disent rien de précis sur un aspect. Solution : une ligne d'annotation par opinion (donc plusieurs lignes possibles par critique), et pas d'annotation quand l'avis n'est pas clair.
- **Aspects difficiles à séparer.** La limite entre réalisation, image et scénario n'est pas toujours nette. Solution : j'ai fixé des règles écrites et je les ai reprises dans la consigne du LLM (par exemple : rythme et montage pour la réalisation, décors et effets spéciaux pour l'image).
- **Méthode par mots-clés limitée.** Une même phrase peut être associée à plusieurs aspects, et le sentiment est souvent « neutre » si aucun mot connu n'est trouvé. Solution : j'ai enrichi les listes de mots, et j'ai gardé cette méthode comme point de comparaison simple plutôt que d'essayer de la rendre parfaite.
- **LLM lent et parfois peu fiable.** Le modèle tourne sur mon ordinateur et prend du temps. De plus, un petit modèle (3 milliards de paramètres) peut inventer des aspects ou des citations. Solution : sauvegarde des prédictions dans des CSV (option `FORCE_RERUN`) pour ne pas tout relancer, et règles strictes dans la consigne (« jamais de citation inventée »).
- **Le few-shot a empiré les résultats.** Je m'attendais à une amélioration. Solution : j'ai mesuré les deux versions et gardé la meilleure (zero-shot), choisie automatiquement par le code dans le notebook 05.
- **Évaluation très stricte.** Une prédiction n'est juste que si la critique, l'aspect et le sentiment sont exactement les mêmes que dans la référence, ce qui explique des scores qui paraissent bas. Solution : j'ai aussi calculé un score au niveau « aspect » seul pour mieux comprendre où se situent les erreurs.
- **Jeu de référence petit.** Avec 50 critiques, certains aspects ont très peu d'exemples (la durée n'apparaît qu'une fois), donc leurs scores ne sont pas fiables. Solution : je l'indique clairement et je ne tire pas de conclusion sur la durée.
- **Problèmes pratiques de code.** Le notebook ne trouvait pas toujours le dossier du projet selon l'endroit où Jupyter démarrait, et les annotations pouvaient être ajoutées deux fois en relançant une cellule. Solutions : détection automatique du dossier du projet, vérifications des fichiers et des colonnes, et suppression des doublons avant d'enregistrer. Aussi, les `review_id` des 300 critiques (numérotées dans le notebook 05) ne sont pas les mêmes que ceux des 50 critiques annotées : il ne faut pas les mélanger.

## 6. Répartition du travail

Ce projet a été réalisé **entièrement par une seule personne** : [Ton nom].

J'ai effectué toutes les étapes : exploration des données, choix des échantillons, annotation manuelle des 50 critiques, développement de la méthode par mots-clés, mise en place et test du LLM avec Ollama, évaluation et comparaison, analyse sur les 300 critiques, et rédaction de ce rapport.

## 7. Conclusion et pistes d'amélioration

- Les mots-clés sont meilleurs pour repérer les aspects, le LLM zero-shot est meilleur pour juger le sentiment.
- Pistes d'amélioration : combiner les deux méthodes (mots-clés pour les aspects, LLM pour le sentiment), tester un modèle plus grand, annoter plus de critiques pour une évaluation plus fiable, et améliorer la détection de la durée.