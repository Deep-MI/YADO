# Model zoo table

`wrapper.py` reads its model list (`-r <name>`, `--list-models`) from the YADO table in `README.md`, between the lines `<!-- model-zoo:begin -->` and `<!-- model-zoo:end -->`. When editing the table:

- Keep both marker lines, each on a line of its own.
- Keep the header row and the separator row (`|---|---|...`) as the first two rows.
- One model per row. The first cell is a link, `[<name>](<url>)`, where the link text is the name of the zip file without `.zip` (the URL may encode it, e.g. `+` as `%2B`). The zip must contain `<name>/config.yml` and `<name>/ckpt/last.pth`.
- The last cell is the MD5 checksum of the zip (32 hex digits), as Zenodo lists it (record API: `https://zenodo.org/api/records/<id>`, `files[].checksum`). The wrapper refuses a download with a different checksum.
- The cells between are free text (they are shown by `--list-models`); the number of columns may change, but must be the same in every row of a Markdown table. Spacing inside the cells does not matter.

Any row between the markers that does not follow these rules stops the wrapper with an error naming the line, when it needs the model list.

Downloaded models go to `output/<name>/` of the repo. The zip and the unpacked folder are temporary entries in `output/` and are renamed to `output/<name>/` only when complete, so an aborted or failed download leaves nothing behind. A model folder that already exists is used as is; delete it to download the model again.
