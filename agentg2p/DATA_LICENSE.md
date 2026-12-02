# Data sources and licenses

The MIT license in [LICENSE](LICENSE) applies to the **code** only. The data on the GitHub releases (dictionaries, and the models trained on them) comes from the sources in this table. The terms of each source apply to its data.

| Source | Dictionaries | Origin |
| :--- | ---: | :--- |
| Montreal Forced Aligner (MFA) pronunciation dictionaries | 73 | <https://mfa-models.readthedocs.io/>, <https://github.com/MontrealCorpusTools/mfa-models> |
| WikiPron | 546 | <https://github.com/CUNY-CL/wikipron>, mined from Wiktionary (<https://www.wiktionary.org/>) |
| CharsiuG2P | 98 | <https://github.com/lingjzhu/CharsiuG2P>, which collects dictionaries from different sources |

- **WikiPron:** Wiktionary content has the Creative Commons Attribution-ShareAlike license (CC BY-SA). If you share data that comes from Wiktionary, share it with the same terms. Also give attribution to the contributors of Wiktionary. This data includes the WikiPron lexicons here, and the models trained only on them.
- **MFA and CharsiuG2P:** Refer to each project for its terms, and for the original source of each dictionary.
- **Models:** The AgentG2P project trained one FST model for each dictionary. It trained each ByT5 model on the MFA, WikiPron and Charsiu dictionaries together ("pooled"), or on one source.

On 2026-11-19, the maintainers of the project confirmed that these licenses permit redistribution. If you hold rights to this data and you see a problem, please open an issue.

When you use this data, cite the original resources:

- Lee, J. L., Ashby, L. F. E., Garza, M. E., Lee-Sikka, Y., Miller, S., Wong, A.,
  McCarthy, A. D., and Gorman, K. (2020). Massively multilingual pronunciation modeling
  with WikiPron. *LREC 2020*.
- McAuliffe, M., Socolof, M., Mihuc, S., Wagner, M., and Sonderegger, M. (2017). Montreal
  Forced Aligner. *Interspeech 2017*.
- Zhu, J., Zhang, C., and Jurgens, D. (2022). ByT5 model for massively multilingual
  grapheme-to-phoneme conversion. *Interspeech 2022*.
- Novak, J. R., Minematsu, N., and Hirose, K. (2016). Phonetisaurus: Exploring
  grapheme-to-phoneme conversion with joint n-gram models in the WFST framework.
  *Natural Language Engineering*, 22(6).
