# Next steps

Nápady na další verzi lokálního buildu (větev `local`).

## Název schůzky z kalendáře

**Cíl:** schůzka se nejmenuje jen „Meeting 14:30“, ale podle události v kalendáři, která v tu chvíli probíhá. Příklad: `202609251430 Bayer sprint review` místo `202609251430 Meeting 14-30`. Název se propíše do složky v `~/Documents/Meetings`, do nadpisu v `transcript.md` i do souboru `.meeting-recorder`.

**Jak by to fungovalo:**
1. Při stisku Start recording (nebo `omarchy-meeting-recorder start`) se zjistí, jaká událost v kalendáři právě běží nebo začíná do ~10 minut.
2. Když je pole „Meeting name“ prázdné, vyplní se názvem události. Když ho uživatel vyplnil ručně, nechá se být.
3. Když probíhá víc událostí najednou, vezme se ta, která začala nejpozději, nebo se nabídne výběr.
4. Bez kalendáře nebo bez shody zůstane dnešní chování („Meeting HH:MM“).

**Zdroj kalendáře:** pracovní Outlook / Microsoft 365 (DataSentics).
- Microsoft Graph `GET /me/calendarView?startDateTime=…&endDateTime=…` vrací události v časovém okně, včetně opakovaných.
- Autentizace: delegovaný přístup (device code flow) se scope `Calendars.Read`. Token se uloží lokálně, podobně jako `~/.sharepoint-cli.env`, ale jako uživatelský, ne aplikační token.
- Alternativa bez Graphu: soukromý odkaz na ICS feed z Outlooku (Publikovat kalendář). Je jednodušší, ale má zpoždění a zveřejní se tím URL s kalendářem.

**Kde to v kódu udělat:**
- Aplikace dnes nemá způsob, jak jí zvenku předat název. IPC příkazy (`src/ipc.rs`, `COMMANDS`) jsou jen `start`, `stop`, `compact` a `pause`, bez argumentů. Jsou dvě možnosti:
  - **A)** Rozšířit IPC o `start --title "…"` a kalendář řešit mimo aplikaci skriptem (`meeting-start`), který zeptá Graph a zavolá recorder. Změna v aplikaci je malá a obecná, dala by se poslat i upstream jako PR.
  - **B)** Dotaz na kalendář přímo v aplikaci (`src/ui.rs`, při `start()`), nastavitelný v `~/.config/omarchy-meeting-recorder/config.toml`. Je pohodlnější, ale víc kódu a jde za rámec toho, co by autor asi přijal.
- Doporučení: **A**. Název se nastaví stejnou cestou jako ruční přejmenování (to už umí přejmenovat složku, transcript i manifest).

**Navazující nápady:**
- Z pozvánky převzít i seznam účastníků jako nápovědu pro jména mluvčích („Remote 1“ → skutečná jména).
- Menu položka „Start Recording“ v Omarchy menu (`trigger.meeting.start`) by volala rovnou `meeting-start`.
