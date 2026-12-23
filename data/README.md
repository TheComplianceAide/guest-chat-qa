# Public chatbot directory

[View all 3,303 listings](All-listings.csv) · [Download the CSV](https://raw.githubusercontent.com/TheComplianceAide/guest-chat-qa/main/data/All-listings.csv)

This snapshot was collected on December 23, 2026. It includes 2,728 hosted chatbot apps and 575 vendor websites. Each row links to its public source. The collection includes community prototypes, commercial products and chatbot builders.

## Sources and attribution

| Source | Listings | URL basis |
| --- | ---: | --- |
| [Hugging Face Spaces](https://huggingface.co/spaces?search=chatbot) | 2,728 | Public Space pages under their publisher handles |
| [AIToolBuzz AI tools database](https://huggingface.co/datasets/aitoolbuzz/ai-tools-database-25k-aitoolbuzz/tree/80bb6218c5315b14360df55c8535cde4654f8245) | 575 | Vendor websites reported in the directory |

The AIToolBuzz subset was filtered, normalized and deduplicated. It retains the original listing URLs and is shared under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/). The repository’s MIT license applies to the software. The CSV contains listing metadata only. It includes no app source code, models, conversation transcripts or browser sessions.

## Reading the snapshot

- `product`, `official_url` and `publisher` identify the listing and its public destination. The publisher is a platform handle or vendor hostname. Vendor ownership and redirects were not independently verified.
- `listing_type`, `source`, `source_url`, `link_basis` and `match` describe the origin of each row and the reason for inclusion.
- `checked_on`, `listing_status` and `last_updated` describe the metadata at collection time. The platform reported 781 running Spaces and 1,947 sleeping Spaces. Availability can change.
- `guest_reply` is `Untested` on every row. The ten-product browser comparison is separate. The application does not feed the directory into a live test.

The list keeps one entry per publisher handle or vendor hostname and removes duplicate normalized names and URLs. Different publishers may offer similar products or reuse the same model.
