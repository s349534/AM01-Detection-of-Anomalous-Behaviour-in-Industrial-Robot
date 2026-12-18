# Preparazione all'orale AM01 (23 dicembre 2026)

Materiale interno: `study/` è escluso dallo zip di consegna.

| # | Documento | A che serve |
| --- | --- | --- |
| 1 | [Guida approfondita al paper](1_guida_al_paper.pdf) | Ogni sezione, equazione, tabella e figura, con autoverifica |
| 2 | [La teoria dietro il paper](2_teoria_del_paper.pdf) | I concetti citati nel paper, da zero, con esempi numerici |
| 3 | [Mappa del codice](3_mappa_del_codice.pdf) | Dal paper ai file, cinque pezzi da saper spiegare |
| 4 | [Domande e risposte](4_domande_e_risposte.pdf) | Domande probabili con risposta da dire a voce |
| 5 | [Scheda di ripasso](5_scheda_ripasso.pdf) | Numeri e formule per l'ultimo giorno |

Si parte dall'1 con il paper accanto, consultando il 2 per i concetti.

I riquadri rossi segnalano le trappole, quelli blu i numeri che **non** sono nel paper.
Le baseline semplici si ricalcolano con `uv run python study/orale/baseline_extra.py`
(servono i dati in `data/processed/`).

Per rigenerare un PDF: `latexmk -pdf 1_guida_al_paper.tex` dentro questa cartella.
