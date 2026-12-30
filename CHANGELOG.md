# Changelog

All notable changes to Blue Onyx Prism are listed here, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Finding IDs (`RR-*`) point to
`docs/history/PRODUCTION_REVIEW.md`, which has the evidence behind each entry.

## [Unreleased]

## [0.3.1] - 2026-12-20

A maintenance release: newer packages for the model export and training environments, and a fix for RF-DETR
training. Nothing to change in your settings. The OpenVINO and ONNX Runtime versions are those of 0.3.0.

### Changed

- **Tray app:** `tray-icon` 0.28 and `tao` 0.38. On Windows the app no longer keeps using the processor after the
  pointer left its icon; on macOS a Control-click opens the menu too.
- **Model export and training environments: newer Python packages (#187).** Ultralytics 8.4.227, transformers 5.26.0,
  huggingface-hub 2.6.0; for training also rfdetr 1.13.0, ultrafast-pycocotools 0.1.20, SciPy 1.18.1, PyAV 19.0.2 and
  yt-dlp 2026.11.23; the toolchain's uv is 0.13.13. Both environments rebuild once, at their next use. Models you
  exported stay valid: the new exporters write the same graphs.
- **Both environments run Python 3.13 instead of 3.11**, which gets security fixes only until October 2027 (3.13:
  October 2029). It comes with the same one rebuild; the service installs it itself, and your system's Python is not
  touched. The old one (under 100 MB, in `tools/python`) stays until you remove the toolchain.

- **The commands for the first account, a forgotten password, the API token and the SAM 3 login say how to run
  them on your system, with a Copy button.** "Run this as the service's account" said little to someone who is no
  administrator by trade. The pages now say which window to open and what it asks for. In Docker they show
  the `docker exec` line instead of a `sudo` line that cannot work there. The sign-in page says how to reset a
  forgotten password on each system, with a link to the guide.
- **A machine that cannot train a model says so before you collect.** Home, the Collect tab and *Suggested next*
  say it beside *Turn on collecting*, and that the frames can be trained on another machine. It used to come up
  only once an export was ready.
- **Config's Night / IR section says what acts by day too.** Only the two thresholds are for night. The person
  width/height limits, the potted plant rule and static-box suppression work in daylight as well, where a width/height
  limit can lose a person who lies, sits or crouches. Nothing changed in what they do.
- **Linux: the comments in the service's unit file say to put your own settings in a drop-in**
  (`sudo systemctl edit blue-onyx-prism`), which updates keep, not in the file itself.

### Fixed

- **`ort:cuda` can be chosen while the service runs on DirectML.** With ONNX Runtime CUDA installed too, the
  Config page greyed it out as not available. Now you can choose it, and it says that the service has to be
  restarted ([Troubleshooting](docs/guides/troubleshooting.md#an-ort-device-shows-as-unavailable)). The other way
  round as well.
- **OpenVINO is not downloaded beside the one that `OPENVINO_INSTALL_DIR` names.** The service uses that one, so its
  own download was never used. When OpenVINO is not in the folder the variable names, Home and the log say so.
- **An OpenVINO that loads but does not work is named in the error.** It is damaged or too old. On Linux and macOS
  the message said that it was not found, as it did of one that does not load. With `auto_download` off, Home now
  links to the download when the service's own copy is damaged.
- **`ort:cuda:N` no longer shows the name of a hidden card** when `CUDA_VISIBLE_DEVICES` hides some of several
  cards.
- **A download no longer replaces a model of your own.** A model you trained and saved under the name of a
  catalog model (`IPcam-general.onnx`) was overwritten without a copy when its class file (`.yaml`) was
  missing: at the next start of the service, after a device change, or by a download you started. A model
  saved over a downloaded one was at risk at the next update of the catalog. Now such a download stops before
  it starts and says which file is in the way and what to do; your model is used as it is
  ([Models](docs/guides/models.md#catalog-models)). A downloaded model file that is damaged looks the same, so
  it is no longer repaired by itself: delete it and download again. A missing or empty one still is.
- **An export no longer replaces a model of your own.** A model saved over one you had exported
  (`yolo26n.onnx`) was deleted when that model had to be exported again after an update. Such an export now
  stops before it downloads anything and says which file is in the way and what to do
  ([Models](docs/guides/models.md#what-an-export-does)).
- **A power cut right after a download or an export no longer leaves a broken file that counts as installed.**
  The files are written out to the disk before they count. On Windows an antivirus that holds a new file for a
  moment no longer makes an install fail.
- **Remove and delete files… keeps the class file another model needs.** With `cam.onnx` and `cam.xml` in the
  models folder, removing one deleted `cam.yaml` too, and the other then ran with the wrong class names.
  *Delete files…* of a catalog model did the same.
- **Delete files… no longer deletes a model of your own under the name of a downloaded or exported one.** It
  went by the file name, so a model you trained and saved as `IPcam-general.onnx` or `yolo26n.onnx` was
  deleted with ours. It now stays, and so do a model you exported by hand and an OpenVINO model
  (`yolo26n.xml`); the page says which file is yours.
- **A class file you edited is no longer replaced or deleted**, by a download, an export or *Delete files…*. It
  stops the next download or export of that model until you move it away or delete it. *Delete files…* also
  keeps a class file that another model in the config uses.
- **Runtimes in use, and exported models during an export or a training, are not removed.** An exported model
  could be deleted while an export or a training was reading its weights, and OpenVINO, ONNX Runtime or the
  CUDA libraries while a `benchmark` on the command line or a second copy of the service had them loaded. Both
  are refused now, with the reason.
- **A download no longer fills the disk.** It stops before it would leave less than 1 GB free, and says how
  much to free and where. Free space is checked before the download, and for an archive again before it is
  unpacked; what is downloaded by then is kept for the next try
  ([The disk is full](docs/guides/troubleshooting.md#the-disk-is-full)).
- **Setting up the training environment or the export toolchain no longer fills the disk.** Auto-label, the overlap
  check, the dataset check, a footage import and a model export set up what they need, up to 6.5 GB, without asking
  for free space. Now they stop before they download anything when less than 1 GB would stay free, and say how much
  to free and where. An outdated environment that is replaced counts as free space, for a training run too, which
  could be refused for space it did not need.
- **A training run or an import is no longer refused with "0 B free" on a network folder** whose server does not
  tell its size.
- **The server no longer restarts again and again when an antivirus program deletes a downloaded runtime.** Each
  install was deleted, downloaded again and loaded with a restart, without end. After three installs that were
  gone again it is no longer downloaded. The model then runs on another device where it can, or says why it does
  not run and what to do. **Download** (Config > Resources) tries again.
- **A changed `download_dir` applies to downloads too after *Restart server*.** Archives were still stored in the
  old folder until the service itself was restarted, so a full disk stayed full. *Restart server* also gets
  downloads going again after an internal error stopped them.
- **A download asked for right after its job was cancelled is no longer lost.** While the cancelled one was still
  stopping, the new request did nothing. Now the download starts again once the old one has stopped.
- **The diagnostics zip of the web page has the logs of the folder in use.** After a changed `log_path`, and
  before the restart that applies it, the zip looked in the new folder and held no log files.
- **With an OpenVINO of your own system in use, the service's own copy is no longer downloaded for a change of
  device while `auto_download` is off**, and the server no longer restarts for one that it cannot use.
- **A command run without the right to read the service's config file no longer answers for an empty one.**
  `list-resources` said "Everything the config needs is installed.", and `setup-code` that there is no config file.
  They now say that the file could not be read, how to run the command on your system, and where the guide says
  [how to give files back to the service](docs/guides/troubleshooting.md#the-service-may-not-read-its-own-files).
- **With `auto_download` off, the message of a missing download shows the whole command**, with the program's folder
  and the service's config file, and that the service has to be restarted afterwards. The short one looked at
  another config file.
- **A deleted HTTPS certificate is reported in the log.** When `cert.pem`, `key.pem` or a file of your own
  certificate was deleted while the service ran, nothing said so until the next start, which made a new
  certificate or, with your own files, left the web UI down. The log now names the missing file, and the service
  keeps using the certificate it has until it is restarted. Files it was not allowed to read are used soon after
  you give it the right, without a restart.
- **Sign-in comes back by itself when the accounts file could not be read for a moment**, because an antivirus
  held it or its rights were wrong. It stayed closed until the file changed or the service was restarted.
- **The page for the first account no longer waits when another process holds the accounts lock.** It could take
  30 seconds to open.
- **`setup-code` and `tls-fingerprint` in Docker no longer list the container's own address**, which nobody
  outside it reaches.
- **With `bind_address` set to one network address of the server, the addresses shown are the ones that answer.**
  `setup-code`, `tls-fingerprint` and the log named `https://localhost:32169/`, where nothing answers then, and
  `diagnostics` left out the running service's devices and metrics. A new HTTPS certificate now names that address
  too; the one you have stays until you run `tls-regenerate`. With `127.0.0.1` the two commands list only `localhost`,
  and with the default `0.0.0.0` no IPv6 address of the server, which the service does not answer on.
- **A mistake in the config file is shown on every page, and a save no longer throws your edits away.** When
  you edited the file by hand and the service could not use it (a missing comma, a value out of range), only
  the log said so. The next save on any page then replaced the file, with every other edit in it, and without
  a save the service did not come up at its next start. Now a red box on every page says what is wrong, and
  goes away once the file is repaired. The Config page asks before it saves over such a file, and your file is
  kept beside the new one as `<config file>.bad-<date>-<time>`; every page says where for 10 minutes. When no
  copy can be kept, nothing is saved. A file the service cannot read is no longer saved over either. A file
  saved with a UTF-8 byte order mark, as some Windows editors do, now works.
  [Troubleshooting](docs/guides/troubleshooting.md) says what to do when the service does not start after an
  edit.
- **A misspelled setting in the config file is no longer dropped without a word.** `confidence_treshold` did
  nothing, and the next save removed it from the file; only for the `collect` section was the log meant to say
  so, and at a start it did not. Now the log and a grey box on every page name each setting this version does
  not know, with the one you probably meant. The file is still used. The models JSON on the Config page says
  which settings it left out of a save
  ([Troubleshooting](docs/guides/troubleshooting.md#a-page-says-the-config-file-has-a-setting-it-does-not-know)).
- **The warning about an overlap rule that names the same label twice is in the log of a start too.** It was
  written before the log was open.
- **Restart server no longer ends the service when the config file lists no models.** Such a file now means
  the default model wherever the service reads it, as it did at a start: the model runs as soon as you save
  the file. The file itself changes only at the next save on a page, or at the next start. `fetch` and
  `list-resources` count that model too, and say so when there is no config file at the path they were given.
- **RF-DETR training no longer fails at its final export check although the model is fine.** Where two candidates
  had all but equal scores, PyTorch and ONNX Runtime could list them in a different order, and the check took that
  for different boxes ("the ONNX export's boxes and rfdetr's PyTorch model's disagree"). A run that failed this way
  keeps its checkpoint: **Retry export** finishes it.
- **An RF-DETR model you trained detects as it should.** Added with *Add to config* or without choosing a
  family, it was run as a D-FINE model. And OpenVINO ran it in half precision on a GPU or an ARM CPU, where
  such a model can lose most of its confidence; now it uses full precision, which is slower. On the machine
  that trained it the model needs no change. For a model trained with 0.3.0 or earlier and copied from another
  machine as `.onnx` and `.yaml`, add the line `family: rfdetr` at the end of the `.yaml` and restart the
  server ([how and why](docs/guides/models.md#adding-a-model-by-path)). Benchmark such models again and save
  their threshold again: saved results, also in Tune and History, and a threshold picked from them are from
  before, and it may now be too low.
- **An export can no longer empty an image of the dataset.** With *X-AnyLabeling: also the unreviewed frames
  sent to review* ticked, a frame sent back to review while the export ran was exported twice, and the second
  copy went through a hard link onto the dataset's own image, which was left with 0 bytes. Such a frame is now
  exported once, and an export never writes over a file that is there.
- **A training dataset never mixes up two held-out images with nearly the same name.** In your own YOLO
  folder, an image in `val` and one in `test` whose names differ only in upper and lower case (`IMG_1.jpg`,
  `img_1.jpg`) are one file on most disks, and the second was written over the first, which could be your own
  image. Two that differ only in the ending (`a.jpg`, `a.png`) shared one label file. The second one now gets
  a name of its own.
- **A list of held-out images that cannot be read stops the training run.** In a YOLO folder of your own, a
  `heldout.txt` or `test.txt` saved as UTF-16 (what `>` in Windows PowerShell 5.1 writes), or one that another
  program held at that moment, was ignored without a word: the images you had set aside for testing were trained
  on. Now the run stops and names the file; save it as UTF-8. Names in the list that match no image are counted in
  a warning. A folder of images or labels, an image or an `export.json` that is there but cannot be read stops the
  run too; such images were left out, and a frame could train as empty. A `manifest.json` that is no manifest is
  named in a warning. The page shows these warnings before you queue the run, and so does `train prepare --dry-run`
  ([Input](docs/training/export.md#input-review-exports)).
- **A class list saved with a byte order mark no longer makes a second class.** Old Notepad and `Out-File -Encoding
  utf8` put an invisible mark at the start of `classes.txt`. The first class then stood twice in the class picker,
  or the model learned a "person" that matched no alert in Blue Iris. A benchmark on such a folder of your own
  images had the same fault. If you trained on such a folder, train again.
- **A power cut right after `train prepare` no longer leaves a dataset with empty files.** An empty label file means
  "no objects", so a training on it would have learned wrong. On Windows an antivirus that holds a new image for a
  moment no longer makes a training run fail while it writes its images.
- **A camera day is never trained on and tested on because two exports split it differently.** With several
  exports ticked, one could hold a day out while another had other frames of the same camera and day to train
  on. Frames of one day are near copies, so the scores read too high. Such a day is now used for testing only,
  and the run names the days and the exports. When nothing is left to train on, the run is refused, and says
  which export to leave out, or to use alone, where that helps.
  A new run of such mixed exports has another held-out set, so its scores no longer compare with those of
  older runs. Runs of exports that agree are unchanged.
- **Review no longer loses or misplaces an edit made while a save is on its way.** The frame could still be
  edited until the next one was on screen, and such an edit was lost without a word; a held arrow key moved a
  box of the next frame, and a save during a drag kept the half-way position. Now the page pauses from the
  save until the next frame is there, and shows it when that takes a moment. After 20 s without an answer it
  is free again, with your edits, and says that the save may or may not have arrived.
- **A refused save in Review stays with its frame.** When the frame changed since you opened it, the message
  names it and **Reload frame** can be pressed at once (it was covered for about 8 s). Back or Next can no
  longer leave the frame meanwhile.
  Saving again after the next frame failed to load, and reloading the page during a save, no longer say that
  someone else changed the frame.
- **Accept or Reject this spot on all frames now changes the frame on screen at once.** It used to wait for
  the other frames, so a save in between stored the box as it was before. It stops when you change that box
  while the other frames are counted.
- **A decision made in Review while you drag a box is kept.** With the mouse button still down, a key such as
  Reject could be lost when a second finger or a save stopped the drag, and Delete could move another box to
  the deleted one's place. Now any other key ends the drag where the box is.
- **An X-AnyLabeling import no longer overwrites work done in Review after the export.** Every checked file
  used to replace its frame's labels, also one you never edited. Now a file you did not edit never replaces
  work done in Review, and a frame changed on both sides is listed, with **Import anyway** if you want the
  file's version. Folders exported by an older version hold no record of the export, so their files are listed
  too wherever they differ from Review.
- **An X-AnyLabeling import no longer rejects boxes you never saw there.** A box that was found or accepted after
  the export, or left out of the export because it was flagged for a decision, was missing from the file and so
  counted as rejected: training then took a real object for a false alarm. Such boxes are now left out of the
  labels; the result says how many and on which frames, and the log names those frames. A box you removed in
  X-AnyLabeling is still a rejection, unless an older version made the folder: then only boxes that were accepted
  count as rejected, since it is not known what the files showed.
- **A box you only adjusted in X-AnyLabeling is no longer a false alarm.** Its old place counted as rejected
  although the object is there. It is now a duplicate.
- ***Import unchecked files too* leaves a file alone when boxes on its frame still wait for your decision.** The
  frame used to become reviewed without anybody having seen them.
- **An X-AnyLabeling import says which files it cannot use.** A second file for the same frame (a backup copy)
  and a damaged file of an exported frame are now errors in the result. Before, the backup could overwrite the
  other file's labels, and the damaged file was skipped without a word.
- **A file X-AnyLabeling marked as failed is counted as unchecked in an import.** It used to be skipped
  without a word. *Import unchecked files too* never imports it.
- **The dataset's clean-up never deletes images you put into a day folder yourself.** They were taken for
  collected frames and went with the oldest once the folder passed its size or age limit. They stay now, also
  with a LabelMe file beside them, do not count toward the limit, and the Collect tab shows them on their own.
- **The dataset's clean-up no longer deletes past a program that is writing labels.** When a command such as
  `blue-onyx-prism train autolabel` held the dataset's lock for more than 30 s, the clean-up went on without it,
  and could delete a frame whose labels were being saved. Now it stops and deletes the rest at its next pass. The
  log says so, and the Collect tab under *Last error* when no error stands there. While such a program hangs,
  saving frames is no longer held up for 10 s each either.
- **The clean-up takes only the deleted frames out of the dataset's list.** The other frames of that day lost what a
  newer version had noted about them, and damaged entries were thrown away. On a network share, a frame whose image
  could not be looked at just then, or whose share was gone for a moment, lost its entry, and Collect and Review
  no longer showed it. Now every other entry stays as it is. `blue-onyx-prism repair-index` brings back frames that
  were lost this way.
- **The clean-up no longer keeps a frame for ever because a class name was only spelled another way.** A model's
  `motorbike` that became your list's `motorcycle` counted as your decision. The clean-up may now delete frames it
  kept before for this reason only, and *Too small* on the Refine tab now hides such boxes too.
- **A box whose class name was only spelled another way is no longer taken for one you changed.** Among boxes
  stacked on one object, such a box was kept instead of one with a better score. The dataset check suggested no
  other class and no tighter box for it; the next check can, and may count more loose labels. After the next
  review export, frames showing nothing but such boxes at a parked spot count toward the 20 kept per spot, so
  training may leave some out.
- **Rejecting boxes of unwanted classes on reviewed frames says what happens to boxes you drew.** The question
  said that all of them are kept; a box drawn by hand is removed when its frame is next saved. The question and
  the message after it now give that number.
- **The bulk accept question counts what it will do.** It names the frames, the boxes that are accepted and the
  waiting boxes that are rejected, and leaves out frames that would fail. A frame it cannot accept, because all its
  boxes are of classes you do not want, is now left as it is; its boxes used to be rejected without a word. Such
  frames no longer use up the number of frames one run takes, so they cannot hold up the frames behind them.
- **No training run starts while the drive of the folder under review is unplugged.** The list of camera days kept
  out of training for good is in that folder, and a missing folder was read as an empty list. The run and its
  preview now say what is missing. This also holds for a folder you chose that was never created: create it if
  nothing was ever collected there. *Retry export* works without the drive.
- **The collector never makes the dataset folder again when its drive is gone.** With the drive unplugged, frames
  went into a new folder of the same name on the system disk. Now nothing is saved until the drive is back;
  detection goes on, Home and Collect name the folder, and collecting starts again by itself. An import into such
  a folder is refused before it starts. This also holds when the dataset folder is a link to the drive, and when
  something else, saved images for example, has made the drive's folder again. If you delete a dataset folder you
  chose while the service runs, create it again yourself. For the same reason
  `blue-onyx-prism train import` creates no dataset folder while one you chose (`collect.dir` or `collect.review_dir`) is
  not there; it still imports into a folder that exists.
- **The finished frames of an auto-label that crashed are kept while the drive is gone.** With the dataset folder
  itself under review, they were deleted at the next start without having been written.
- **A save says that the drive is gone.** When it went during the save, Review said that someone else had changed
  the frame, and reloading it dropped your edits. The edits now stay, and you can save again when the drive is
  back.
- **Review and auto-label say that the folder is missing instead of "nothing found".** With the drive of the folder
  under review unplugged, the bulk tools, the camera spots, auto-label with its preview and the overlap check
  answered as if nothing matched, and a spot could make an empty folder in the drive's place. A class list saved
  meanwhile says that the waiting boxes were not rejected, and how to have it done later.
- **An image that is missing or cannot be read no longer stops labelling with a model.** The other frames are
  labelled. The frame itself is left as it was, and the summary says how many frames got no result and names
  the first.
- **Auto-label says what it left out.** A run in which no frame got a result ended as done, and files it could
  not read were mentioned only in the preview. When the labelled frames cannot be put in the review queue, the
  error now says that they are saved and where to find them. *Find missing labels* now also says how many
  unreviewed frames stay out because of their own limit.
- **Self-training no longer sends a frame back to review for a box you already rejected.** When a newly trained
  model found that box again, the frame went back as "1 new box" and left your exports, with nothing on it to
  decide. A box that was rejected as a duplicate, by a rule, by score or class in bulk, or by saving the frame
  can still bring the frame back. So can a model's hint (such as a box below the threshold) that you rejected by
  itself without a reason: it is stored like one that saving rejected.
- **An import no longer takes in the dataset's own pictures.** A folder that holds the dataset or the training
  folder, a whole drive for example, brought them in a second time, so that they could be used for training and for
  testing. Those folders are now left out, and an import of one of them is refused. Of the folder under review and
  the one the frames are saved to, only the frames are left out; clips beside them are still read. To add an image you
  put into the dataset folder yourself, copy it to another folder first
  ([Import](docs/training/import.md#sources)).
- **A video you imported before is not imported a second time.** Under another name, date or camera, its frames could
  be used both for training and for testing, which makes a model look better than it is. An import now skips such a
  video, and all but one of several copies in one folder, and names it with the date it came in. The preview
  leaves it out too. To import a video again, delete the frames it left; the message names the files. Videos
  imported before this version are not recognised. A video from the web is known by its file, and from some large
  sites (YouTube, for example) also by the site's ID
  ([Import](docs/training/import.md#sources)).
- **A video from an ordinary web page no longer leaves a piece of its URL's query in the frames' records.** For a
  page with a plain video tag, that piece could be a token.
- **An image that goes or cannot be read during an import no longer stops it.** It is left out and counted.
  Folders that cannot be read are counted too, and a chosen folder that cannot be read is named as the error.
- **An import that stops while it writes says how many frames are already in the dataset.** This also holds
  after a Cancel. For a video URL it also names the frames to delete before you import it again: they would come in
  twice. When the frames cannot be put in the review queue, it says that they are there and where to find them.
- **A dataset check or overlap check no longer ends as done when the drive went.** With the drive of the folder
  under review unplugged during the check, it could end with "0 frames checked". Now it fails and names the
  folder. The exception is a Linux mount point used as the folder itself, which stays behind empty. The
  overlap check also says how many files it could not read, before it starts and at the end.
- **Auto-label shows why a run was not queued.** The message stood at the top of the form, out of sight from the
  button. The page now goes to it. With *Hide the classes left unticked* and nothing left to hide, the first press
  of the button did nothing; now it starts the run.
- **Turning the update check on or off no longer asks for a restart.** `check_updates` always applied at once, but
  the pages counted it as a change that waits for a restart.
- **Settings that need the service or the program restarted say so until that is done.** The note for a changed
  `log_path` or `log_format` went away after **Restart server**, although that does not apply them. A changed
  `openvino_dir` or `onnxruntime_dir` was said to need only **Restart server**, which cannot replace a library that
  is already loaded. The message after a save and the note at the top of the pages now say which restart is needed,
  and the restart buttons show only when they would apply something. The note also stays when the Windows service
  starts its server again in the same process, for example after a failed start.
- **`--force-cpu` and `--save-ref-image` stay on until the program ends.** *Restart server* or an edit of the
  config file switched them off. Now only the end of the program does, or you on the Config page.
  They are still never written to the file by themselves.
- **A `log_level` edited in the config file applies within 2 s.** The pages showed the new level at once, but the
  log kept the old one until *Restart server*. The Windows service now also takes the level of a config file that
  was repaired after a failed start.
- **After a restart that fails, the time zone and log level in use are again those the pages show.** Times and file
  names could go on in the time zone of the file that was not used.
- **A log level set on the Logs page right before or during a restart of the server stays.** The restart could put
  the old one back.
- **Restart server no longer loses ONNX Runtime after a changed `onnxruntime_dir`.** When the new folder was empty,
  mistyped or removed from the config, and no other install was found, the `ort:` devices were gone. The
  library in use now stays in use until the service or the program is restarted.
- **No false advice about `OPENVINO_INSTALL_DIR` on Windows.** After **Restart server** with a changed
  `openvino_dir`, the log and the status page told you to unset a variable that the service had set itself.
- **The fingerprint a command prints is the one of the certificate in use.** When the service started for the first
  time, or renewed its HTTPS certificate, while `setup-code`, `tls-fingerprint` or `tls-regenerate` ran, each could
  make a certificate of its own, and the printed fingerprint did not match the browser's. Now they take turns and
  use the one that is there; `tls-regenerate` still always makes a new one, and the service switches to it. A
  certificate with less than 30 days left is still renewed by the service, which changes its fingerprint.
- **A GPU that stopped answering is no longer tried again and again.** The model was loaded on the same GPU
  again after 10 s, and each try could keep another copy of it in GPU memory. Now the model runs on the CPU
  (or another GPU) until the driver answers or the service is restarted, and Home says so. A benchmark in the
  service does not start on such a GPU, and labelling with one of your models uses the next device.
  In a benchmark, the row of such a GPU now says that saving the run replaces the model's earlier results on
  every device (History keeps them), and advises to benchmark all its devices again once the GPU answers.
  Home also says so when the model had left that GPU for lack of memory and it stopped answering at a later try.
- **A model no longer keeps loading for good when its GPU stops answering in the middle of the load.** When one
  of its first inferences failed while another never returned, the model could stay at "initializing" until a
  restart, and so could the models after it. Now it goes on to the next device.
- **A second GPU is no longer passed over while the service frees models on another one.** After several stopped
  loads at once, a model could land on the CPU although the second GPU was fine.
- **Annotated images go on being saved after an internal error in one of them.** Such an error ended the saving
  until a restart, and the log said that the queue was full. Now only that image can be missing.
- **The check by a second model (`verify`) comes back after an internal error in it.** It stayed off until the
  model was loaded again. The requests being checked at that moment still get an error; later ones are answered
  unchecked until it runs again, about 10 s at most.
- **Compare no longer calls a model clearly worse after one camera day.** With labelled objects on a single
  camera day (a single image on the built-in sets) every difference looked certain. Now such results show
  without a ±, the models share a rank, and the headline says that there are too few camera days to tell
  them apart. Their order stays. This also holds for the held-out frames of a model you trained, and a
  threshold picked on a single day asks before it is saved. History calls
  no such difference better or worse, also for older runs that were saved with a ± of 0.
- **Compare's headline says whom it speaks of when some models are left out.** It could call a model the best
  while one marked "too slow" scored higher. Now it says, for example, "of the combos that are not too slow".
- **Compare no longer calls a model the best when none found anything.** With a score of 0.00 for every model it
  still named one, and for ROC AUC with 0.50, which is guessing. Now it says that none is the best, and so do the
  report and the command line; without any accuracy score they say that the order is by speed, and a fast model
  that found nothing is no longer their best either. The note on a flat curve names this as its first reason; it spoke
  only of the night model.
- **Compare no longer calls a model fast that refuses requests in the burst test.** Its time covered the
  answered requests only, and with no answer at all Compare showed the time of one image at a time
  instead. Now more than 5% refused requests is "too slow", with or without a speed budget, the chip says
  why, and a burst without an answer reads "no answer". Such a model moves down on Compare, and under *Best
  first* on Home and Stats, without a new run. History compares the refused requests too. Its older entries
  did not record them, so their burst times show without a verdict. The CSV has the burst test in three new
  columns at its end.
- **Benchmarks on held-out and exported frames count by camera day, as on Your cameras.** Each frame counted
  on its own, so a threshold was judged on near copies of the frames it was picked on, and the ± came out too
  small. Saved results change at once, without a new run: the ± is usually wider. With fewer than 4 camera
  days the figures are marked low confidence; they can also be higher than before, because they are then counted
  on the frames the threshold was picked on. Tune, its *Save all* and *Use as default* ask before they save such a
  threshold, and `--apply-threshold` saves it with a note. Frames without a known camera or date
  still count one by one. History does not judge the goal metric against older runs on frames that are neither
  Your cameras nor a built-in set.
- **History no longer calls a model more accurate because its labels were corrected.** When the images or their
  labels changed between two runs, their accuracy shows without a verdict, with the reason. Speed is still judged
  when both runs have the same number of images; runs of another number never compared, and still do not.
  The report names no best model when the labels changed between its models. The Trained models tab says when the
  runs of a group were not scored on the same images and labels, and its Comparison does not compare them. Runs
  saved before 0.3.1 did not record their labels and are judged as before.
- **A Comparison of training runs that says *not comparable* no longer marks the best values.** Only the time
  still has one, and the runs are in the order they were queued instead of best first.
- **The recommended device is one that keeps up with a burst.** The fastest device was recommended even when it
  refused most requests of its burst test. Now another device that is as accurate is recommended, and the text
  names each one that was passed over and what it refused. When all of them refuse too many, it is the one that
  refused the smallest share. This needs a new benchmark with the burst test.
- **`auto` prefers a GPU that keeps up with a burst too.** Among devices that are as accurate, one that refused more
  than 5% of the requests of its burst test now comes after those that kept up; it is still used when they cannot
  run. The CPU stays last, as before. The order is worked out from the saved results at each start, so after this
  update a model on `auto` can move to another device without a new benchmark, also to another one than those
  results still recommend. To keep a device, choose it for the model on the Config page.
- **The benchmark report, and the command line after a run, name the threshold that Tune saves.** Both
  printed the best one of another calculation, which Tune does not save. They now list the value per model
  and device with the images it was picked on, or why there is none, and say how to save it;
  `--apply-threshold` benchmarks again and saves what that run picks, unless you add `--threshold-search`.
  The old figures stay, marked as the curve on all frames. The recommendation no longer names the old value,
  also not that of results you already have.
- **Tune, `--apply-threshold` and the API's `all=1` no longer save a threshold picked on images the model was
  trained on without a word.** It can be too high or too low for new images. *Save all* on Tune left it out
  already; now `--apply-threshold` and `all=1` do too, also with `confirm=1`, and name the model with the reason.
  *Save* on Tune asks first, and `--threshold-search` shows the reason. When the record of a model's training
  cannot be read, they say that instead, on Your cameras. Frames that the benchmark left out because the model
  had seen them do not count. Not changed: a value you choose yourself, the threshold that is saved when a
  trained model becomes the default, and the value the Config page fills in when you choose another device.
- **An Undo on Tune that failed can be pressed again.** It took its own button away. *Save all* and *Save thresholds
  only* also wait for each other now: the second took the Undo of the first away.
- **With several models, the report says "Best" only when all of them were scored on the same images** and
  trained on none of them. A model you trained counts as scored on the same images when it saw none of Your
  cameras' frames.
- **ROC AUC on Compare no longer counts a frame as a sure alert because of a fixed night threshold.** With *As
  served* and a night threshold, a weak detection on a night frame ranked above every other frame.
- **ROC AUC and Youden's J show no ± when all frames without an object are from one camera day**, and the
  grade is no goal figure without a labelled object: it was the speed's alone.
- **Compare no longer ranks a model that trained on frames of an export shown together with Your cameras.**
- **Compare and Tune say which classes they count.** Compare takes the ones all models have, Tune the model's
  own, so one model can show two figures.
- **An As served result missing on Compare no longer says that its model is not in the config.** It says how to
  run it.
- **A runtime that a model waits for is loaded without a restart by hand.** When the service had started with
  nothing to download, a runtime (OpenVINO, ONNX Runtime, the CUDA libraries) fetched later for a changed
  device, or with the Download button for a model that had failed without it, was installed but not used: the
  model stayed on another device or failed until someone restarted. The same happened when a model was
  switched to a runtime downloaded earlier. The server now restarts itself to load it, and the message after
  such a switch says so. The large CUDA downloads count too when you fetch them by hand with
  `allow_large_downloads` off: one restart, once both are installed. If another build of ONNX Runtime is in
  use already, restart the service or the program yourself.
- **A damaged runtime no longer makes the server restart over and over.** When a file of a runtime in use was
  deleted (by antivirus software, for example), the repaired copy waited beside it for the next start of the
  service, but the server restarted itself again and again to load it. Now it does not, and the log says to
  restart the service or the program.
- **The server no longer ends when a restart finds no runtime that loads.** If an installed runtime turns out not
  to work and there is no other, the server keeps serving its pages and the models show why they failed. Before,
  the program ended, and a service was started again and again. A service also starts when there is no runtime at
  all; one that is there but does not load still ends the start, and the service tries again.
- **Restart server no longer loses saved settings.** When the new settings could not start (an `openvino_dir`
  whose library does not load) or the config file was damaged, the server went back to the settings of its last start, and
  the next save wrote those over the file. Now it goes back to what ran, with everything saved and applied
  since.
- **A deleted or mistyped `openvino_dir` or `onnxruntime_dir` no longer keeps the service from starting.** When
  the folder was missing, empty or without the library, the service could stop at every start, or restart over
  and over, for example after the folder of a release archive was deleted. Now it uses the runtime it downloads
  (until that is there, an OpenVINO that is installed on the system), and Home and the log say which setting to
  correct. Your config is not changed.
- **With `auto_download` off, models run on the OpenVINO of the system.** They failed as missing a download
  although that one was loaded and worked.
- **A corrected runtime folder is no longer said to need a restart of the service** when no such runtime is
  loaded yet: *Restart server* is enough.
- **A repaired or updated runtime is put in place at the next start.** The repaired copy of an ONNX Runtime or of
  the CUDA libraries that had lost a file while in use was never used, also not after a restart of the service, and
  an update of a runtime no model uses stayed beside the old one. The model, the Download button and the
  *Resources* row now say that a restart of the service or the program is needed, and in a server that runs as
  administrator or root, that only a start without those rights does it.
- **Linux packages: the service runs the package's program after a change from the release archive.** The unit
  file of the archive's install script stayed in `/etc/systemd/system` and hid the package's. The deb and rpm
  packages now rename it, or print a warning with the commands when it was edited.
- **Linux, macOS: importing a video from a web address no longer leaves files named `tmp....tmp-Frag1` in the
  system's temp folder.** One could stay when a version of the video broke off after its first part, for example
  because its key was missing. You can delete old ones.
- **Windows: saving no longer fails because an antivirus or the search indexer has the file open for a moment.**
  Labels, records and benchmark results are now tried again for up to a second, as the config file already was.
- **Files can be saved again on drives that refuse a change of file rights** (some network shares and other
  mounts on Linux and macOS). The first save of a file worked there and every later one failed.
- **A review export is on the disk before it appears.** After a power cut just after an export, its folder could
  be there with empty files. An empty label file means "nothing here", so a training run would have learned the
  objects of those frames as background. A large export takes longer for it,
  on a hard disk clearly so.
- **Frames imported on the command line are counted while the service runs.** After `blue-onyx-prism train import`
  the Collect tab, the Train area's strip and Home went on without them, often until a restart. While a page is
  open, the strip and Home now show them within a minute or two; reload the Collect tab to see them there. An
  import on the Import tab is counted too when the collector was busy at its end.
- **The Storage card counts exported images.** They are the dataset's own files under a second name, and were
  counted neither with the dataset nor with the export: 10 GB exported of a 40 GB dataset showed as 30 GB. Now
  the dataset's row and the total have them, and an export's row says how much it shares. A training folder inside
  the dataset folder is no longer counted twice.
- **The list of training runs is no longer lost when the training folder's drive was not connected.** When the
  service had started, or a job was started, before the drive was there, it took the list for empty. The next stop
  or job then wrote that over the real one: the scores, settings and comparisons of every run and the job history
  were gone (models and run folders stayed). Now the service waits for the drive, starts no job meanwhile and says
  which folder it misses, on the Train tabs too, which said "No trained model yet". With the drive back the runs
  show without a restart. A run that was interrupted before, or whose drive went away while it trained, keeps its
  **Retry export**. A review export into the missing folder is refused too. One to another folder no longer adds
  held-out days to a camera that has too few, because a run on that drive may have trained on them. A
  `training.dir` you write into the config file is now made only when the folder above it exists; otherwise create
  the training folder yourself ([Training folder](docs/training/train.md#training-folder)).
- **Several training runs are queued together, or none is.** With several scenes, seeds or models, one refused
  run (a name that already trains, for example) made the Train tab say "Not queued" although the runs before
  it were queued and started. Now nothing starts then. `blue-onyx-prism train run` with the same model given
  twice also ends before anything is queued; it used to leave a run that made no model in the list.
- **Training no longer replaces or deletes a file of your own.** A class file `mycams.yaml` in the models folder,
  with no `mycams.onnx` beside it, was overwritten when you trained a model named `mycams`, and deleted when its
  install failed. So was a `mycams.provenance.json`, and the class names of an OpenVINO model `mycams.xml` were
  replaced. Now the run is refused before it trains, and the message names the files in the way. If one appears
  during the training, it stays, and the run keeps its **Retry export**
  ([Install](docs/training/train.md#install-register-and-benchmark)).
- **A trained model is no longer installed in the place of a drive that is not connected.** With a folder on a USB
  drive or a network share in *Install the model in*, the model could end up on the system disk below the mount
  point, out of sight once the drive was back. Now the run fails and says that the folder is not available
  ([Install](docs/training/train.md#install-register-and-benchmark) has the one exception, on Linux). The command
  `train run --install-dir` makes a new folder outside the data folder only when the one above it exists, and so
  does a run for a `models_dir` that is set to a folder outside it.
- **The Jobs tab says why Cancel, Finish now, Pause and Resume do nothing while a `train` command runs.** It
  shows the command's jobs with these buttons, and they answered that there is no such job. Now they say that
  another process runs it, and *Finish now* says how to finish that training early and keep its best epoch.
  Ctrl+C in the command cancels all its jobs, and a cancelled training makes no model.
- **The Trained models tab opens quickly with many runs.** Every view read all files of every finished run to show
  how much space deleting them frees: about a second for 50 runs on a fast SSD, longer on other disks. Sizes are
  now kept for up to 10 minutes, and a view stops measuring after a moment. Some rows may then have no size yet,
  and *Remove and delete files* works without it. The Jobs tab does the same for failed and cancelled runs.
- **The Storage card shows *unknown* for a dataset, training or models folder whose drive is gone**, and why,
  instead of 0 B.
- **A deleted frame no longer keeps the others out of the review queue.** When one frame of an import, an auto-label
  run or a selection on the Collect tab was deleted meanwhile, none was queued and the import or run failed. Now the
  others are queued and the message names the deleted ones. An auto-label that crashed is also no longer
  written to the label files again at every clean-up because of such a frame.
- **What an auto-label had finished when it crashed is no longer lost or left out of the review queue.** A frame that
  could not be looked at was taken for a deleted one, and so was every frame when the dataset's drive was not
  mounted and its mount point was empty; the finished boxes were then thrown away. Now they are kept and tried again
  at the next clean-up, which no longer writes on the frames that are done. Frames the run had written before it
  crashed are now queued for review too.
- **Folders that cannot be read no longer change the camera days held out for good.** An export could take a camera
  whose held-out days were in such a folder for one without any, and hold out more of its days for good. Now it adds
  none and says why.
- **A camera day that a training run used, or that a queued run may use, is no longer held out for good.** An export
  could put such a day on the list of days kept for testing only. Training then lost it, and the model that had
  trained on it was compared on its own training frames. When the records of the runs cannot be read, an export adds
  only the days its split always holds out, and says so. Days that are on the list stay there
  ([Camera days held out for good](docs/training/export.md#camera-days-held-out-for-good)).
- **An export no longer holds out more days because the frames of the held-out ones could not be used.** When their
  label files could not be read, had a class you took off the class list, or were sent back to review, their
  camera counted as one without held-out days, and up to two more of its days were kept from training for good. The
  report now names those days and says what to do. The held-out tag in the benchmark's "Your cameras" follows the
  same rule, so it can move to another day.
- **An export with a class filter adds no camera days to those held out for good.** Each one could take up to two
  more days of a camera from training, often the few with the rare class it was made for. Days on the list are
  still held out. When a camera has fewer than two held-out days in such an export, the report says so.
- **The dataset's sizes are right again soon after a network share dropped for a moment.** Frames of a day whose
  files were not found then could count as images you put there by hand, outside the size limit, for up to a day.
  And while the dataset is within its size limit, one day folder that can never be read no longer makes the service
  read all of it every hour.
- **Collect no longer says that collecting is stopped after you changed its settings.** After a stop for a full disk
  the reason stayed until the next frame was saved. Now it goes when you change the collection settings; if the disk
  is still full, it comes back with the next frame to save.
- **Frames whose list cannot be read are no longer taken for none.** While another program or a missing right keeps a
  day's `index.jsonl`, the review queue or a folder from being read, Review counts it as unreadable, the log names it
  once, and it is read again as soon as that works. *Rescan folder* and `blue-onyx-prism repair-index` no longer call
  such frames unlisted and say how many files and folders they could not read (`repair-index` names them), an export
  says that frames are missing, and an auto-label over a queue it cannot read says that instead of "no frame matches".
- **A box too thin to see no longer keeps a frame from being saved.** A model can leave one under 1 pixel at the
  edge of the picture. It is now left out; one you drew, moved or gave another class is still refused. Accepting many
  frames at once does the same, and leaves a frame to you when such a box is all it has.
- **A device that may not use the detection API can no longer cost Blue Iris its connection while the server is
  overloaded.** With many refused uploads that never finished, such a device could make the server close Blue Iris's
  connection after a 503 answer, and Blue Iris's next request on it could fail.
- **An upload refused because uploads hold too much memory is always answered 503.** When the rest of such an upload
  did not arrive, the answer was 200 with "Request body not received", and it counted as `body_timeout` instead of
  `upload_budget` in the metrics.
- **A refused new account keeps the username you typed.** After every error of *Add an account* on the Config page
  the field was empty. The passwords still have to be typed again.
- **Without JavaScript, the Config page's answers are complete.** After a form was saved or refused, the API token
  card, the *you* beside your account or both could be missing (after *Rotate token* also with JavaScript). After a
  refused save of the server settings the HTTPS port was the old one again, and the next save kept that. A refused
  form now has the status of the error (such as 400 or 409) instead of 200. This also goes for a script that posts to
  `/config` or `/config/models` without `Accept: application/json`.
- **`no` and an empty value switch a setting off in `POST /config`**, as on the other routes. They switched on
  `force_cpu`, `allow_large_downloads` and the other on / off settings of that form.
- **For scripts: a request whose URL cannot be read gets a JSON answer.** Some routes answered a field given
  twice, or `/v1/train/switch-preview` without its `id`, in plain text. A detection request with a model name that
  cannot be read now gets the usual detection response, and a `/static/` name that cannot be read is a 404
  instead of a 400.
- **Benchmark results that cannot be read are no longer shown as "run a benchmark first".** When `benchmark.json`
  was damaged, or another program held it, Compare, Tune and Images looked as if nothing had ever been measured.
  Now they and the Config page say what is wrong with which file. History does the same for
  `benchmark-history.json` and no longer shows the last results as if they were all there is. A delete in History
  could then even save an empty history; it is refused now. The ranks on Home and Stats, the benchmark's frame
  pictures and `GET /v1/benchmark` also stayed empty after the file could be read again, for as long as something
  kept asking for them; now they come back.
- **A benchmark run no longer loses earlier results that History does not have.** After an update of the
  runtimes the first run drops the earlier results of every model. When History held none for a model, for
  instance because they came from 0.1.0, and that run failed, or was of another model, they were gone. Now they
  go into History first, and when it cannot take them, a copy of the results file keeps them. A failed run of
  a model whose earlier result was not in History replaced it in the same way.
- **Removing a model, or a Re-score of Your cameras, no longer loses results this version cannot read**, such as
  those a later version saved for another model. The file is copied aside first, as a benchmark run does.
- **A file in an image folder that does not read as an image no longer fails the benchmark.** It is left out with a
  warning. (A damaged image whose first bytes are still good can fail it as before.)
  A PNG named `.jpg` in a folder with YOLO labels is no longer left out. A `manifest.json` that lists `objects` for
  only some images says that they are not used.
- **A threshold search (`--threshold-search`, `POST /v1/benchmark/threshold-search`) with the tag `night`, `day` or
  `ir` covers the same frames as the run's own columns.** It went by the tags in `manifest.json` only, so a folder
  without tags had no night frames.
- **History's sentence also says when a run did better or worse in the burst test.** It could read "speed about the
  same" for a run that refused many requests.
- **Cancel works while a benchmark waits to save.** When another process held the results file, it had no effect
  for up to ten minutes. And a service stopped at that moment no longer says that a device may have hung.
- **A network share that is switched off no longer makes Home and Stats wait** when the images of a benchmark lie on
  it.
- **`POST /v1/benchmark/history/delete` with an empty `model` or `run_id` deletes nothing.** With `all=1`, an unset
  variable in a script deleted the whole history, or every run of the model.
- **A review export that a training in another process may use is not removed.** While a
  `blue-onyx-prism train` command ran and its list of runs could not be read, *Remove* on the Storage card deleted
  the export under it. Now it says why not, also when no such command runs and the list cannot be read.
- ***Clear* on the Storage card names what it could not delete**, for example an old log file that is open in another
  program. It said "nothing to clear".
- **The Train area says when files or folders could not be read.** They were left out without a word, so the
  status strip, the Dataset tab and the Findings, Static objects and Coverage cards of Refine showed counts
  that were too low. Now each says how many it could not read. An export whose `export.json` cannot be read is
  marked on the Dataset and Train tabs, and the strip no longer calls every reviewed frame new since that
  export. Review's Recommended order uses your held-out days and training results again as soon as their files
  can be read; before, that took a change of the file or a restart.
- **Review no longer answers from half a list for a moment after an internal error.** When reading a big folder
  stopped on such an error, the next frame and the counts could come from the part read so far.
- **RT-DETRv2 and D-FINE train on the GPU you chose.** On a machine with two or more NVIDIA GPUs they took all of
  them, whatever the choice. This is not yet tried on such a machine.
- **A video URL whose title ends in half an emoji can be imported.** After the whole download the import failed
  with "yt-dlp reported no downloaded file", at every try. A video length that is not a number did the same.
- ***Finish now* is no longer lost when you click it just as a training restarts after running out of memory.**
- **Retry export works for a run that was given a certain GPU which was since taken out or got another number**, as
  long as the machine still has one it can train on. The export itself runs on the CPU. When no training environment
  for a GPU of this machine is installed, it asks for `allow_large_downloads` instead of downloading several GB.
- **The batch suggested from an earlier run on an NVIDIA GPU counts all the memory it needs.** On some cards it was
  twice what fits, and the training then ran out of memory and started again with half of it.
- **Folders of finished trainings are no longer called lost when the list of runs could not be read.** With a
  damaged, locked or newer `runs.json`, `train list` and the Storage card said that an earlier version had lost
  their records, and to delete them if you do not need them. Now they name the file that is in the way and say to
  keep the folders until that is solved, also while a training uses one of them. When every record could be read,
  they say what such a folder may be: a run you removed from the list, for example.
- **When the service stops, a running training is told at once, also with a slow or hung training drive.** It was
  told only after the list of runs was written, which could take all the time there was. A training that had
  failed just before the stop keeps its own error instead of "interrupted".
- **Cancel, Finish now and Pause no longer say that there is no such run** when a training has just ended and its
  checkpoint is still being checked. They say that it has ended.
- **A failed run says why it has no *Retry export*** when the list of trainings made here cannot be read. The
  button was missing without a word.
- **`train prepare --public` checks your datasets and the output folder before it downloads the public night
  images.** A wrong dataset folder, or an output folder that is not empty, was reported only after the large
  download.
- **A lock file in the training folder that cannot be opened is named.** The Jobs tab said that a `train`
  command was using the folder, and to press Ctrl+C there.
- **The dataset check no longer says that no training has finished, or that a run's folder is gone, when the list
  of runs could not be read.** It names the file.
- **The tray / menu bar app follows a changed port.** After a change of `port` or `bind_address` it said
  "starting (waiting for the web server)" until you quit it and opened it again; now it finds the new one by
  itself, where it may read the service's config file (on macOS it usually may not). When nothing answers for
  a minute it says so and names the address it asks
  ([Tray / menu bar icon](docs/guides/install.md#tray--menu-bar-icon)). Started with `--port`, it keeps that
  port and follows only `bind_address`.
- ***Open Web UI* of the tray / menu bar app opens the right page after a change of `https_port`.** It went to
  the old port, and on macOS usually to 32169 whatever the port was.
- **The tray / menu bar app says when it and the service are of different versions**, in its tooltip, for
  example when it stayed open during an update.
- **Tune's *Save all suggested* saves the thresholds that Tune suggests.** It saved Compare's, which are picked on
  the classes that all compared models have, so adding or removing another model could change what was saved for this
  one. The table now shows the same values as the model's own view, and *Save all* leaves out what cannot be saved,
  such as a model that is no longer in the config, and says why.
- **Saving a threshold on the Benchmark pages no longer fixes the device of every model.** *Save all suggested* wrote
  the current device into each model's settings, also where you had chosen none, so these models no longer followed
  the global device. If you used it: on the Config page, choose *Global* as the device again for the models that
  shall follow it. After Undo the page also forgets the device you had chosen.
- **Saving a device on the Benchmark page says when it starts a download.** It said "Reloading the models on their new
  devices", also while the runtime for the device was still being downloaded. The answer also says when a model was
  not reloaded, and where your config file is kept when a save replaced it.
- **The Goal dialog saves the goal and the accuracy weight together or not at all.** When the weight was refused, the
  goal was saved all the same, and the message said that nothing was. It also says when the saved results could not be
  re-ranked for the new goal.
- **The benchmark's History never shows another device's figures under the chosen one, and names figures of another
  goal.** An F1 and a recall at a target looked like one series, and the saved threshold's line mixed the devices it
  was recorded for (a run that does not say for which shows "-"). The comparison of two runs has the earlier run first,
  and a missing value is no longer called "within noise".
- **History no longer compares Grades with different accuracy weights.** After a change of the weight, a run could look
  better or worse with the same detections. Such a Grade now shows with its weight, as one of another goal. Runs saved
  before this version do not say their weight and are compared as before.
- **Compare says why a model has no result on these images** instead of "not run": its last run may have failed, or
  kept no predictions. p95, p50 and p99 say whether they are the time of the burst test or of one image at a time.
- **A benchmark report is no longer written from half the results.** When the results or the stored predictions cannot
  be read, *Save report* says so and what to do. While the predictions cannot be read, *Save as default* on the Run step
  and saving the accuracy weight in the Goal dialog no longer replace the saved results' exact thresholds with rough
  ones.
- **The Run step no longer asks for an image set when a folder of your own is ticked.** It says that it does not know
  the number of images.
- **The Run step lists a run's warnings,** such as images that were left out, while the run goes and after it. They were
  only in the log and in the answer of `GET /v1/benchmark`.
- **The command `diagnostics` saves the zip of the running service**, with its recent log, the same as the web
  page. On Linux and in Docker its zip had no log at all unless `log_path` is set. When the service does not
  answer, it still makes one from the files, and says why and where the log is. Log files that it may not read
  are named; it called them missing.
- **`benchmark --threshold-search` with `--apply`, `--apply-threshold` or `--report` does what these say.**
  With stored predictions it only searched and left the other options out without a word. Devices recommended
  on other hardware are not saved, and options that do nothing without a run are named.
- **`benchmark --apply` and `--apply-threshold` name each model they did not change, with the reason.** They
  said that the config already had the recommended devices or confidences also when there was nothing they
  could save. `--apply` no longer asks for a restart: a running server loads the models on their new devices
  by itself.
- **History's trend chart shows a Grade inside the chart.** Its scale ended at 1, but a Grade goes up to 4, so the
  points were drawn above the chart. A Youden's J below 0 was drawn below it, on Tune too.
- **`POST /v1/benchmark/apply` with `all=1` no longer saves devices that were measured on other hardware.** The same
  name can mean another device on this machine. It is refused with the reason, as `--apply` does; a `model` with a
  `device` is saved as before. Thresholds from such results are still saved, and the answer and the Tune page say where
  they come from.
- **`benchmark --json` prints one JSON document.** With `--threshold-search` it was two, or tables between
  them, and a download wrote its progress into it. When saving the results, `--apply` or `--report` fails
  after the run, the document is still printed, with the error in it.
- **`benchmark --iou` refuses 0 and 1 at once**, not after the run.
- **A folder typed for `benchmark --images`, `--gt` or `--dataset dir:` is looked for in the current folder**,
  as every other path on the command line. A relative one was looked for in the data folder. A folder in the
  data folder keeps its short name (`dir:pics`) when you type a relative path to it, so its results stay with
  those of the config's set.
- **The benchmark in the terminal agrees with the Compare page.** The ± is the larger side of the interval, a
  row that is not ranked shows `-` instead of a rank, and figures counted on the frames their threshold was
  picked on are no longer called cross-validated, on the page neither.
- **`benchmark` shows its progress also when it runs one device per model**, not only with `--all-devices`.
- **`benchmark` says so when the results of earlier runs cannot be read**, instead of leaving their figures
  out of the comparison and the report.
- **`benchmark --rescore --report` is refused.** It wrote no report and did not say so.
- **`blue-onyx-prism-benchmark` uses the `timezone` of your config**, as `blue-onyx-prism benchmark` does.
- **A command's error is shown once**, not a second time as a log line. When it names another command
  (`blue-onyx-prism setup-code`), a line below says how to type it on your system. So do the log lines about
  signing in and the API token.
- **A problem while `benchmark` saves its results is shown once in the terminal**, not as a log line and again
  as a warning.
- **`list-resources` no longer says that everything is installed when something is missing that it cannot
  download.** It says that there is nothing to download, and the list above it has the reason.

### Security

- Exports and training switch off transformers' Hub kernels (`USE_HUB_KERNELS=NO`): since 5.25 it loads compute code
  from the Hugging Face Hub by default. The scripts already ran offline, so none was ever fetched.

### Internal

- The installer tests also upgrade from 0.2.0, not only from the latest release.
- The newer tray crates bring `glib` 0.22, which ends the advisory GHSA-wrw7-89jp-8q8g on the dependency list. No
  build ever contained `glib`: it belongs to the Linux side of the tray crates, and the tray app is Windows and macOS only.

## [0.3.0] - 2026-12-19

Everything since 0.2.0, grouped by what you will notice. Read **Upgrading** before installing over 0.2.0.

### Upgrading

- **OpenVINO 2026.5.0** (0.2.0 shipped 2026.4.0; development builds since had 2026.4.1). The runtime is updated in place, or, while a running service
  has it loaded, at its next start (244 MB on Windows, 85 MB on Linux x86_64); the Docker image
  moves to `openvino/ubuntu24_runtime:2026.5.0`. The Linux archive still needs only glibc 2.27, and
  Intel's notes for 2026.5 drop no GPU: the UHD 630 (Gen9.5) still runs `openvino:gpu`, and every
  model checked still agrees with the CPU (the benchmark's rule). On the GPU (f16), YOLOv5 and
  YOLOv9 detections are bit-identical; YOLO26 and the DETRs differ slightly (a few boxes scored near
  the threshold change sides; yolo26s now keeps 73 of the CPU's 74 confident boxes, 70 before) and
  run faster (on a UHD 630: yolo26s 65 -> 46 ms, RT-DETRv2-S 178 -> 115 ms, D-FINE-S 106 -> 79 ms,
  MegaDetector RT-DETR 214 -> 127 ms; YOLOv5, YOLOv9 and RF-DETR within 5%). The first start after
  the update compiles each GPU model again (once; about a minute for eight models on a UHD 630); the
  earlier compiled file stays beside the new one in the model's cache folder. CPU results are
  bit-identical. Models need no new export: the service's exports are ONNX, and IR files made with
  OpenVINO 2026.4 load unchanged. For exporting by hand, the OpenVINO Python package is
  `openvino==2026.5.0`.
- **ONNX Runtime CUDA 1.32.0** (0.2.0 shipped 1.31.0; development builds since had 1.31.1; issue #187). The `cuda` flavor is updated in place, or,
  while a running service has it loaded, at its next start (291 MB on Windows, 446 MB on Linux, both
  under the `allow_large_downloads` gate). It still has kernels for the GTX 10-series (compute
  capability 6.1 on Windows, 6.0 and up on Linux) and uses the same `nvidia-cuda-libs` (CUDA 12.8,
  cuDNN 9.10). The `cpu`, `directml` and `coreml` flavors stay at 1.24.4.
- **Windows MSI: the service runs as its own virtual account.** `BlueOnyxPrismService` now runs as
  `NT SERVICE\BlueOnyxPrismService` instead of Local Service, so no other service running as Local
  Service shares its account or logon session (another one could open the service's process and
  read its memory: the HTTPS key, sessions). The upgrade switches the account and keeps the data
  folder, the HTTPS certificate and your accounts; the folder's permissions already named this
  account. Nothing to do, unless the GPU is no longer used after the upgrade (Home shows a CPU
  device): then report it, with the service log.
- **Windows release archive: the service's data lives in `C:\ProgramData\BlueOnyxPrism`.** The
  service of `scripts\install_service.ps1` now starts with the data root's config
  (`--config C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json`, the MSI's folder and
  rule; `-DataRoot` names another, which must pass the name rule of the folders the config names
  and hold no program; one whose permissions name LocalService is refused: use a new one, or have
  an administrator remove LocalService's entries), and the install dir holds only the program: the
  service gets no permission there any more. `-InstallDir` and `-DataRoot` must be full paths by
  their full (not 8.3) names, and the install dir is never in the users' profiles. The script checks everything below the install dir (no link, no other owner, no
  entry letting another account write, an inherited one included, no hard-linked exe or DLL), sets
  its DACL, and only then runs the service's exe. It refuses while the MSI is installed. **An
  install made by an earlier version of the script is not upgraded in place**: its config and
  data sit beside the exe, where its service could change them, so the script refuses before any
  change when the install dir or the folder of the exe the installed service runs holds a config
  or a non-empty `models`, `dataset`, `auth` or `training`, and when that service's command line is
  not a quoted full `.exe` path without `%` (remove such a service with `sc.exe delete`). Upgrade
  by hand (README "Upgrading an archive install"): remove the old service (`uninstall_service.ps1`
  from the old folder; it keeps the data), extract the new release to a new folder and run its
  `install_service.ps1 -NoStart` (the service stays disabled until the last step, so no restart
  starts it while data is copied), check that `sc.exe query` says STOPPED, copy `dataset`, `models`
  and `training` (without its runs' `work`) with `robocopy /E /XJD /XJF` (no junction or symbolic
  link is copied or followed) and the config into the data root (set `download_dir` to the data
  root and `cache_dir` and `log_path` to folders in it; `models[].path`, `models[].classes` and
  `training.datasets` that name the old folder must name the copies; check `allowed_networks`,
  `detection_clients`, the TLS paths, `onnxruntime_dir` and `openvino_dir`), never `openvino`,
  `onnxruntime`, `tools`, `cache` or `auth`, run `install_service.ps1 -NoStart` again, which checks
  every folder and file the copied config names and walks the data root through paths of any
  length (a junction or link anywhere but inside `tools`, a permission entry of its own for any
  account but Administrators, SYSTEM, TrustedInstaller, the administrators' own accounts and the
  service, an inherited one letting another account change it, a conditional entry or a NULL DACL
  is refused, naming the paths; what cannot be read refuses too), delete the old folder with
  `blue-onyx-prism-service.exe --remove-data-folder <old folder>` (never follows a link; on a
  partial delete, run it again) before the service first starts, create your account again with
  `user add` (a new HTTPS certificate and API token too), then run `install_service.ps1` without
  `-NoStart`, which sets the service automatic and starts it. When the old service ran as
  LocalService, NetworkService or a named account, the refusal says what to do before copying
  (take the old folder from that account with `icacls /setowner` and `/remove`; disable and sign
  out a named one). `-Account` LocalService or NetworkService is refused. A file or folder the
  service reads that the config names (`models[].path`, `models[].classes`, `tls_cert_path`,
  `tls_key_path`, `training.datasets`, `benchmark.datasets` folders) outside the install dir and
  the data root must be in no profile and in an existing folder only administrators and the
  service can change; `openvino_dir` and `onnxruntime_dir` must be in no profile either. A folder the config names outside the data root that
  already holds files gets the service's Modify only when its permissions already hold the grant
  (an allow entry for the service that files and folders inherit, at least Modify; a read-only or
  deny entry does not count); `collect.dir`, `collect.review_dir` and `training.dir` follow that
  rule too, and none may be in `<data root>\auth` or `<data root>\tools\hf`. Config keys are read
  by their exact case, as the service reads them: a key in another case is refused. The users'
  profiles include every profile Windows lists, wherever it lives, for the install dir, the data
  root and every folder the config names. The MSI's dataset restore step copies with `robocopy
  /E /XJD /XJF /COPY:DAT`. Use `--config` with the data
  root's config for console commands on the service's config.
- **Behaviour change (command line, run as administrator or root): commands that load the
  runtimes or run the tools check their folders first.** The console server (`blue-onyx-prism`
  with no command), `list-devices`, `benchmark` (and `blue-onyx-prism-benchmark`), `fetch
  --resource model:<name>` and the `train` jobs, run elevated (Windows: an elevated prompt or
  SYSTEM; Linux and macOS: root), refuse when a folder they would use (OpenVINO, ONNX Runtime,
  `cuda-libs`, `tools`; for `train` the training folder) can be changed by anyone but
  administrators and this account, which includes the service's account in every installed
  layout. A folder that does not exist yet is judged by the folder it would be made in, so an
  elevated `fetch --resource model:<name>` on an installed layout is refused up front. The message
  names the folder and who else can change it, and the ways around it: the web UI (device
  dropdown, Benchmark, Train), the command without administrator rights (Linux and macOS: `sudo -u
  blueonyx ...`), or a runtime in an admin-only folder (`openvino_dir` / `onnxruntime_dir`).
  Commands that load nothing (`admin-token`, `user`, `setup-code`, `tls-*`, `hf-*`, `service`,
  `download-models`, `setup-*`, `list-resources`, `diagnostics`, ...) do not check these folders (the
  ones that write have a rule of their own on Linux and macOS, next), and the
  Windows service and services running as their own account are never refused. An elevated run
  also leaves a downloaded runtime update for the next ordinary start, compiles models without the
  model cache (slower first loads), `train retry-export` checks the run's `work` folder, and a
  container run as user 0 is checked like root (the image's own OpenVINO and ONNX Runtime pass: both belong
  to root). Not only elevated: `fetch --resource
  model:<name>` and the `train` jobs that only run tools now look for a system CUDA install by its
  files instead of loading its libraries. On Windows a drive root above the folder (`C:\`) may
  give others the right to delete it, which some PCs give Authenticated Users and which cannot
  delete or rename a drive root. README "Commands run as administrator or root".
- **Breaking (Linux and macOS): root no longer writes in a data folder of another account.** Every
  command that changes or creates a file (`user add`, `setup-code`, `admin-token`, `hf-login`,
  `download-models`, `fetch`, `setup-*`, `add-model`, `repair-index`, the `train` jobs, ...), and
  `diagnostics`, refuses
  under plain `sudo` when the config file, the data folder, a folder it writes to or anything above them
  belongs to an account other than root or the user who ran `sudo`. That is every installed layout. Run it
  as the service's account: `sudo -u blueonyx ...` (macOS: `sudo -u _blueonyx ...`); the message names the
  account. Change scripts that run `sudo blue-onyx-prism ...`. The service itself, `service ...`, commands
  that only read, and containers (`BOP_IN_CONTAINER=1`, now set in the image too) are not affected. See
  "Commands that write, run as root" in docs/guides/network-and-accounts.md.
- **Linux and macOS archives: the files belong to root.** The 0.2.0 `.tar.gz` files carried the build
  machine's account number, so unpacked by root (`sudo tar`) the programs could belong to another account
  of that number. Give such a folder to root once: `sudo chown -R root: <folder>`.
- **macOS: `stdout.log` moves to `/var/log/blue-onyx-prism-launchd`**, a folder of root's (the system
  rotates that file as root). The old file stays in `/var/log/blue-onyx-prism` and can be deleted; the daily
  logs do not move.
- **Linux packages need `util-linux`** (for `runuser` and `setsid`; every distribution installs it by default).
  Install scripts and packages (macOS too) now stop the service first and end everything else that runs as its
  account; removing a Linux package and `--purge` do that too.
  A command you started by hand as that account is ended as well, and not started again.
- **Windows MSI: the firewall rules name the service's program** (`blue-onyx-prism-service.exe`), so they open
  the ports for nothing else; so do the rules of `install_service.ps1`. A `PORT=` or `HTTPS_PORT=` given to setup
  is remembered for later upgrades and repairs. 0.2.0 did not remember it: if you installed 0.2.0 with
  `PORT=`, pass it once more when you upgrade. Otherwise its old rule stays and is open to any program;
  remove it in an elevated PowerShell with `Remove-NetFirewallRule -DisplayName "Blue Onyx Prism (<port>)"`.
- **Web UI: class files are `.yaml` or `.yml` only.** Adding a model, or changing its `classes`, no longer
  takes another kind of file, nor one inside the data folder's `auth`, `tools`, `openvino` or `onnxruntime`.
  Entries already in the config keep working, and the config file and `add-model` take any name.
- **Import refuses a video URL with a user name or password in it**: download such a video yourself and
  import the file. 0.2.0 also wrote the full URL of an import into the logs, the list of jobs
  (`training/tasks.json`) and the import records, and the upgrade does not clean those: if you imported a URL
  with a password or a token in it, change that password or let the token expire.
- **A browser page that posts to the detection API under a host name needs that name in `allowed_hosts`**
  (403 otherwise). IP addresses and `localhost` need nothing; Blue Iris, `curl` and scripts are not affected.
- **The open routes no longer give the reason of a failure.** Detection answers, the `detail` of `/v1/status` and
  a failed `/v1/status/updateavailable` point to the server's log. The JSON fields are unchanged, and the
  signed-in Home and Test pages still show the reason.
- **Breaking (Review tab): the keys moved to the home row.** Five keys now do a different write:
  `d` rejects (was unsure, now `t`), `r` answers no to a suggestion (was reject, now `d`), `t` marks
  unsure (was real, parked, now `Shift+T`), `e` answers yes to a suggestion (was confirmed empty, now
  `Shift+E`) and `x` rejects as a duplicate (was zoom to box, now `f`). The others: next / previous
  box `w` / `q` (were `j` / `k`), next frame `g` (was `n`), previous frame `Shift+G` (was `p`), zoom to
  box and fit are one key, `f`, reject the rest `Shift+D` (was `Shift+R`), keep the best of stacks
  `Shift+X` (was `Shift+U`), suggestion yes `e` / no `r` (were `y` / `w`), the quarter look `Shift+Q`
  (was `q`), image mode `v` and spotlight `b` (swapped). New: `Ctrl`/`Cmd`+`S` saves & next and
  `Ctrl`/`Cmd`+`Z` undoes (never while typing in a field, never with AltGr). `j`, `k`, `n`, `p`, `u`
  and `y` do nothing now. `r` on an overlap suggestion ignores it on this visit (the file keeps it
  unanswered). The page shows the old and new keys once to anyone who reviewed in that browser
  before, with a mouse or at the first key on a touch device; `?` lists every key. Digits,
  `Shift+1`-`9`, `Shift+0`, `Enter`, `Delete`, `Esc`, the arrows, `h`, `l`, `i`, `o`, `[` `]` `{` `}`
  and `?` are unchanged on QWERTY. On AZERTY the digits now follow the key's place: the unshifted
  digit row picks a class and `Shift`+digit gives a reason (before, the unshifted row did nothing and
  `Shift`+digit picked a class when no box took a reason); the number pad picks a class only with
  NumLock on.
- **Breaking (Windows MSI): a data folder of 0.2.0 or earlier stops the upgrade.** Those versions
  left `C:\ProgramData\BlueOnyxPrism` writable by every account on the PC, and the service loads
  DLLs and models from it. Setup now makes the folder so that only administrators, SYSTEM and the
  service can change it (every user can still read the folder and the config in it, for the tray),
  and when an existing one fails that check it stops, changes nothing and leaves the installed
  version running; with 0.2.0 or earlier installed (or a development build from before this
  rule, also numbered 0.2.0) and a folder or file at that place, setup stops before it starts. The
  one manual step, in an elevated PowerShell, before running the installer again: `Stop-Service
  BlueOnyxPrismService; Rename-Item C:\ProgramData\BlueOnyxPrism BlueOnyxPrism.old`. OpenVINO,
  ONNX Runtime, the models, the tools and the cache download, export or build again. Do not copy
  the old config back: set your settings and models again, and copy back only your dataset, with
  `robocopy ... /E /XJD /XJF /COPY:DAT` as README, *Upgrading from 0.2.0 or earlier*, describes (it
  leaves junctions, symbolic links and permissions behind). An old version installed into a folder other than
  `C:\Program Files\Blue Onyx Prism` stops setup too: uninstall it first, after setting its data
  folder aside (its uninstall deletes it). `REMOVEDATA=1` deletes the folder only when it passes the same check, and
  deletes it by handle (`blue-onyx-prism-service.exe --remove-data-folder`, run as SYSTEM): a
  junction, symbolic link or mount point in it is deleted as the link and never followed, even
  one the service's account swaps in during the delete (`rd /s` would have followed it).
- Windows MSI: the data folder, `auth` and `tools\hf` are granted to the service's own SID
  (`NT SERVICE\BlueOnyxPrismService`, the account it now runs as, see above) instead of LocalService,
  which other Windows services share. The service can no longer delete or rename the data folder or
  `auth` themselves, nor change the permissions of the files it creates (an OWNER RIGHTS entry). An
  upgrade moves the earlier permissions over. On a data folder of a pre-release build that granted LocalService, every file
  and folder with explicit permissions, a protected DACL or a NULL DACL (a `training` folder with
  its own DACL, the config, anything another LocalService process could have re-permissioned) is
  reset to inherit the data folder's, never following a link; one it cannot reset is named in a
  WARNING line of the MSI log. A file that needs a reset and also has a name outside the data
  folder (a hard link) is left as it is, since its one set of permissions would change under that
  name too: all such files are named on one WARNING line with their count. Hard links whose names
  are all inside the data folder (training runs and review exports make them) are reset like any
  other file (names read with `fsutil hardlink list`, by path, best effort). `scripts\install_service.ps1` gives a separate `download_dir` the
  same split.
- Windows MSI: setup checks that the data folder the service uses (`DATADIR`) and the program
  folder are `C:\ProgramData\BlueOnyxPrism` and `C:\Program Files\Blue Onyx Prism`, and its
  PowerShell steps load only Windows PowerShell's own modules.
- **Breaking (Windows MSI): the program folder is always `C:\Program Files\Blue Onyx Prism`.** Setup
  runs programs from it with full rights, so it must be a folder only administrators can change:
  the install-folder page is gone and `INSTALLFOLDER=` is refused. An install in a folder you chose
  moves there on upgrade (what the MSI did not install stays in the old folder).
- **Breaking (Windows archive): `scripts\install_service.ps1` checks before it changes anything.**
  It refuses an install dir other accounts can write (extract the archive as administrator into,
  for example, `C:\Program Files\BlueOnyxPrism`), a folder above it or the data root that another
  account could rename, a `download_dir` on a drive without permissions (exFAT, FAT, a network
  path) or one that exists without a protected DACL, and junctions where the service writes. A
  `models_dir`, `cache_dir`, `save_image_path` or `log_path` outside the install dir and the data root
  must pass the data root's rule before it gets the service's Modify grant: never a drive root or
  anything in the Windows folder, Program Files, Program Files (x86), ProgramData or the profiles
  folder (such as the all-users StartUp folder), never a path through `AppData` or `Start Menu`,
  never the install dir or the data root, and an existing one owned by Administrators, SYSTEM or an
  administrator with nobody else able to write to it, with a protected DACL or empty (a new or empty
  one gets those permissions). One inside the install dir or the data root may have no junction or
  link on its way down, and every path must be a plain drive path (no `\\?\`, `\\.\`, `\??\`,
  network path or `:` after the drive letter, no leading `\` or `/` without a drive, which names
  a folder on whichever drive the reading program runs from, and no space at either end or control
  character). A reinstall needs the service stopped:
  the script refuses while it runs, then waits up to 60 s for every process of the service and
  refuses while one is left, so nothing of it changes the folders between the checks and the
  permission writes; the last wait comes before the old service is deleted, so a refusal leaves
  it registered. A process of that name whose owner cannot be read counts as the service's while
  it runs. A file it grants the service Modify on must have one name (no hard link). It no
  longer resets the ACLs below the install dir (`auth` and `tools\hf` keep their own), and
  `-CheckOnly` runs just the checks.
- Windows: an `auth` (or `auth\tls`) folder that is any reparse point is refused, not only a junction
  or symbolic link: a data folder inside a OneDrive or other cloud-synced folder, where `auth` becomes
  a cloud-files placeholder, no longer starts. Keep the data folder out of synced folders.
- **Breaking: the web UI moves to HTTPS with a login.** It is served at `https://<server>:32169/`
  (`https_port`, a self-signed certificate: compare its fingerprint with `blue-onyx-prism
  tls-fingerprint` once) and every page needs a sign-in with a username and password, from every
  address, this machine included. The first account is created at `/setup` with the one-time code
  `blue-onyx-prism setup-code` prints on the server (or `blue-onyx-prism user add <name>`).
- **Breaking: the plain HTTP port (32168) serves Blue Iris only**: the detection API, `/v1/status`,
  `/v1/status/updateavailable`, a minimal `/v1/config` and static files. Browsers opening a page
  there are redirected to HTTPS; other requests get 403, except Blue Iris's online check (`GET /`
  from a non-browser), which gets a short JSON line naming the HTTPS address. Blue Iris needs no
  change.
- **Breaking: the plain HTTP port refuses `Authorization` on every path**, the detection API
  included (403, before anything is compared): a token sent there travels in clear text. A script
  that sent one to the detection API on port 32168 must drop the header (the API needs none).
- **Breaking: a browser's cross-site POST to the detection API is refused** (403) on both ports:
  `Sec-Fetch-Site: cross-site`, or an `Origin` other than the server's own host and port
  (`Origin: null` included). Blue Iris, `curl` and scripts send neither header and keep working;
  a page on another site that posted images here stops working.
- **Breaking: `max_image_pixels` defaults to 24000000** (was 50000000), and the decoder may
  allocate at most 8 bytes per pixel of it. A config file of an older format that holds exactly
  50000000 moves to the new default at the first start, once, with a warning; set it again
  (an 8K camera sends 33177600 pixels) if a camera sends larger frames. The config file's `format`
  becomes 2: release 0.2.0 has no `format` and ignores it (it keeps the value written), while a
  build of this branch from before this change refuses the file. A downgrade round trip moves a
  chosen value again: 50000000 set on purpose here, then saved by 0.2.0 (which drops `format`),
  reads as the old default and moves to 24000000 at the next start of this version; set it again.
- Detection under load: decoded frames kept for saving, the night model or the verifier share a
  1 GiB budget (a frame past it is answered without that work, with a warning); multipart part
  headers count toward the upload budget; when several addresses send detections at once each
  gets a fair share of the slots (503, `requests_rejected_total{reason="fair_share"}`), while a
  single Blue Iris keeps them all (one client: every loopback address together, an IPv6 address
  by its /64). Signed-in answers are `no-store` by default, Sign out clears the
  browser's cache of the site, and every answer carries `Cross-Origin-Resource-Policy`.
- **Breaking: `/v1/stats`, `/prometheus`, `/v1/devices` and `/` need a sign-in or the API token**
  (`Authorization: Bearer`, HTTPS only; `blue-onyx-prism admin-token` prints it). Point Prometheus
  at `https://<server>:32169/prometheus` with `authorization` and the server's certificate (README,
  *Signing in*).
- **Breaking: `allow_remote_admin` and `--allow-remote-admin` are gone** (read, ignored with a
  warning, dropped from the file at the next save). The `bop_admin` cookie is no longer accepted
  and is cleared. If remote administration was on, the API token is rotated once at the first
  start, since it travelled over plain HTTP: scripts must read the new one.
- **Breaking: only the local network is answered**: loopback, link-local addresses, this
  machine's own addresses and the private subnets (inside `10.0.0.0/8`, `172.16.0.0/12`,
  `192.168.0.0/16`, `fc00::/7`) of this machine's network adapters that are up (Hyper-V, WSL,
  Docker and VPN adapters included), re-read every 30 s and after a refusal. The blanket private
  ranges are gone: a client on another private subnet behind a router is refused until its network
  is in `allowed_networks` in the config file. A public or carrier-grade NAT subnet an adapter is
  on (a bridge-mode modem, a VPS, Tailscale's `100.64.0.0/10`) is never local: it needs
  `allowed_networks` too (the log names each one with its line). Every default gateway of this
  machine is refused too (port-forwarded internet clients can arrive from the router's address);
  only an exact `/32` or `/128` entry in `allowed_networks` lets one in, which a NAT'd virtual
  machine calling the host may need. Each refusal (403 answer and log line) names the exact line
  to add. In the Docker image (`BOP_IN_CONTAINER=1`) the private ranges stay, with no gateway
  refusal: the published port is the gate there, and the compose file no longer suggests
  publishing on all interfaces.
- The footer's and Home page's links to `/v1/vision/custom/list` are gone (a browser on another
  machine would be refused by `detection_clients` and raise a false alarm).
- **Breaking: the detection API answers `detection_clients` only**, a new config-file key: `"this
  machine"` (the default: loopback and this machine's own addresses), `"lan"` (the default in the
  Docker image) or a list such as `["this machine", "192.168.1.20"]`. **Blue Iris on another
  machine needs its address there.** A refused call gets 403 in the CodeProject.AI error shape, an
  ERROR in the log (and the Windows Event Log) and a warning on the Home page naming the line to
  set. The Test page now posts to the signed-in `POST /v1/test/detect`, which token scripts can
  use too.
- `CF-Connecting-IP`, `True-Client-IP`, `X-Client-IP`, `X-Cluster-Client-IP` and
  `Fastly-Client-IP` join the forwarding headers that can only refuse a request.
- Upgrading from 0.2.0 keeps every file: config, label files, sidecars, the review queue, training
  runs and tasks, benchmark results (checked by frozen 0.2.0 fixtures and the Linux and macOS
  install-then-upgrade tests). The Windows MSI is the exception: its manual step (see *Upgrading*
  above) leaves the old folder aside and brings back only the dataset. Training history moves out
  of `runs.json` into each run's `history.jsonl` at first start.
- Going back to 0.2.0 is not supported: 0.2.0 reads `runs.json` and `tasks.json` all or nothing, so
  one record of a kind it does not know (an overlaps task, say) makes it see an empty list, and its
  next save writes over the file. Copy the training folder (`<data root>/training`) first if you
  may go back.
- **`log_timezone` becomes `timezone`, default `local`.** One setting now covers log timestamps,
  file and folder names (run folders, exports, reports, diagnostics zips, daily log files, and the
  day folders and frame names of newly collected or imported frames) and every time shown on
  pages, in the CLI and in reports. An old `log_timezone` is read once and saved as `timezone`; its
  old default `"utc"` counts as unset, so existing installs switch to this computer's zone (pick
  UTC on the Config page to keep it). Timestamps stored inside records stay UTC, and so does the
  Blue Iris `timestampUTC`. Existing UTC day folders are kept: on the day of the switch, a UTC
  folder and a local one can share a date (docs/DATASET.md, "Time zone"). Blue Iris clip names
  are now read as local time in that zone (they were read as UTC).
- **Breaking: web UI URLs follow one rule, with no aliases.** API routes (anything that is not
  a page: JSON, an image, a zip) are under `/v1/`; a page's form posts are under that page
  (`<page>/<action>`). The old URLs answer 404. Blue Iris and the detection API, `/v1/status`, `/v1/status/updateavailable`,
  `/v1/config`, `/prometheus`, `/v1/diagnostics`, `/login`, `/logout` and `/setup` do not move.
  A script that changes the log level must post to `POST /v1/logs/level` (was
  `POST /config/loglevel`). Pages left open across the upgrade need a reload. Moved:
  - `GET /stats.json` -> `/v1/stats`; `GET /logs.json` -> `/v1/logs`;
    `POST /config/loglevel` -> `/v1/logs/level`
  - `POST /config/models/remove` -> `/v1/models/remove`; `POST /config/admin-token/rotate` ->
    `/v1/admin-token/rotate`; `POST /config/accounts/{add,remove,unlock,password,sign-out-everywhere}`
    -> `/v1/accounts/...`
  - `GET /dataset/image`, `/dataset/sidecar` -> `/v1/dataset/image`, `/v1/dataset/sidecar`;
    `POST /dataset/{settings,review,resume}` -> `/train/collect/...`
  - `GET /v1/training` -> `/v1/train`;
    `/v1/training/{metric-columns,dataset-classes,balance-preview,compare,switch-preview}` ->
    `/v1/train/...`; `GET /v1/training/import/preview` -> `/v1/import/preview`;
    `POST /training/autolabel/preview` -> `/v1/autolabel/preview`
  - `POST /training/import` -> `/train/import/start`; `POST /training/autolabel` ->
    `/train/autolabel/start`; `POST /training/{queue,datasets,dir,remove-env}` -> `/train/train/...`;
    `POST /training/{use,revert}` -> `/train/models/...`;
    `POST /training/{cancel,finish,pause,resume,remove,retry-export}` -> `/train/jobs/...`
  - The redirects from the old pages `/dataset`, `/review` and `/training` to the Train area are
    gone (404); bookmarks need `/train/collect`, `/train/review` and `/train/train`.
- **Model export and training environments: newer Python packages (#187).** Ultralytics 8.4.216,
  transformers 5.24.0, onnxruntime 1.32.0, onnxslim 0.1.99, PyYAML 6.0.4; for training also rfdetr
  1.12.1 (with hotcoco 1.2.1 and vernier 0.6.0, which it requires), accelerate 1.16.0, peft 0.22.0,
  faster-coco-eval 1.8.1, simplejpeg 1.10.1 and PyAV 18.1.1; filelock 4.3.1 (OSV advisories); the
  export toolchain's uv 0.13.9. The export and training environments rebuild once, at their next
  use. A model trained after this can come out slightly different from the same run before it
  (new trainer versions); exports already on disk stay valid and are not exported again (the same
  weights give the same detections: YOLO26 and DEIMv2 graphs are byte-identical, RF-DETR's gains
  only shape bookkeeping with bit-identical outputs). The auto-labeler follows
  two upstream changes so its proposals stay as they were: its RF-DETR keeps the traced inference
  (rfdetr 1.12 changed `inference()`), and its MegaDetector keeps Ultralytics' NMS overlap of 0.7
  (Ultralytics lowered the default to 0.5 in 8.4.208).
- **Retry export needs a run trained by this version.** Training runs that failed earlier can no longer
  be exported again with **Retry export** or `train retry-export`: there is no record of what they
  left. Train them again. The same goes for runs in a training folder that was moved or renamed.

### Added

- `check_updates` in the config: `false` stops the update check against GitHub.
- The Config page shows the licence of each catalog model's weights (IPcam-general: AGPL-3.0).
- `blue-onyx-prism diagnostics` and `GET /v1/diagnostics`: a zip to attach to a bug report.
- `test-blue-onyx-prism --rate --duration`: an open-loop load test.
- A refreshed web UI shell: one side menu on every page (grouped Data / Label / Model / System, with
  live counts on Review, Refine and Jobs), a Menu drawer on phones and tablets, an Auto / Light / Dark
  theme switch at the foot of the menu (remembered in the browser, applied before the page paints),
  one set of type sizes, spacing and colours, and tap-to-pin `?` help from one glossary. The Train
  tabs are menu items now; the Jobs item shows running / paused / queued for any job (training,
  imports, checks, benchmarks, exports). A browser's "page not found" uses the same look.
- A calmer Review page:
  - The work area fits the window, so a new frame never scrolls the page. The side panel takes the
    width its buttons need and no more.
  - On phones and tablets (900 px or narrower) the frame comes first, and the six answers sit in one
    bar at the foot of the screen with the question above them. The overview opens with `o` or
    View. On a phone on its side the bars stay at the foot.
  - One help line, a colour legend under the frame, and chips that explain themselves on a tap.
  - The counts are one line, with the rest behind Counts.
  - Every button shows its key.
  - "Anything missing?" names its keys, and the card says when `s` first asks for that last look.
- The Train area's counts mean one thing each, wherever they show, and each has a `?` that says
  what it counts:
  - *Frames collected* is the dataset folder's index count, as on Home and Collect (the strip used
    to show a larger count from another walk).
  - *To review* is the Review list, on the strip and the rail badge alike; frames whose details
    file is missing or unreadable count too, and Review lists them as unreadable. Unreviewed frames never sent to that list are not lost: the strip and Collect show them
    as *not sent to review*, with a link that lists them.
  - Collect's "Review queue" line counted the lines of `review-queue.jsonl`, reviewed frames
    included; it now shows the frames to review and the frames not sent, and says when the folder
    under review is not available instead of counting 0.
  - *Boxes reviewed* (Dataset's coverage table) counts the accepted and drawn boxes of every
    reviewed frame: unsure boxes and classes off your list are left out, and spellings of one class
    are merged (motorbike and motorcycle). An export can train on fewer (reopened frames, frames it
    cannot read, boxes under the size floor).
  - *Exports* are the folders the Train tab offers. The Dataset tab lists the saved ones too
    (*Train on it* ticks a saved folder as saved; a missing one has no link) and says when more
    than the 20 newest exist.
  - Review's counts say *Reviewed, these filters* and *Left, these filters*; its Counts details
    add *Reviewed in the folder* (the strip's number, whatever the filters).
  - One set of apply words on every page, from one place (`ApplyWhen::tag` and the `ui::applies`
    macro): *applies on save*, *applies after restart*, *applies after a process restart* (Config's
    Server and Models cards, Collect's settings, the Dataset tab's classes, Logs), each beside the
    name it belongs to instead of on a line of its own. Config's Models card loses its accent
    border.
  - Review's narrow rail puts a badge right of its icon instead of over it and fits a window about
    760 px tall (the theme's legend for screen readers only; tighter items with a mouse). A finger
    gets a 44 px hit box on term chips, a table head's sort button (not one beside a `?`) and the
    brand. A card that starts with a smaller heading (Benchmark History's *Compare two runs*,
    *Trend*) has no blank band above it.
  - Review: a drawn box's line names its class and how to change it (*Box 9 drawn as person (1-9,
    0 or It's a… changes its class; z undoes)*); the card says *Box 6*, not *Box 6 of 8*;
    *Accept proposals* and *Reject the rest* (both copies) are disabled while they would do
    nothing; *Real, parked* is offered only for classes that park (the labels answer's
    `parkable`), and `POST /v1/review/spots/parked` refuses a person, an animal or a class this
    build cannot place (400; it accepted them before). A parked spot of a person or an animal
    saved before still accepts boxes in auto-label runs until it is retired: *Forget this spot* on
    the card of a box accepted there, or *Camera moved: forget spots* for the whole camera.
    Benchmark History's *not comparable* line
    says *no reason recorded* when a run gave none.
  - Names with their scope: the rail's and tab's *Models* of the Train area is *Trained models*
    (*Trained* on Review's narrow rail; Config keeps its Models tab); the refine job is named
    *Refine check* on Jobs (its filter and rows), in Last lines and on the strip (Review's
    *Dataset check suggestions* keep the feature's name); the Trained models table's heads say
    *Person R (held-out)* and *Vehicle R (held-out)*, and their `?` and the Benchmark's Recall `?`
    say how the two differ (one class on held-out frames; every scored class on the set's images).
  - Collect's disk line (*Disk used (frames and their details files)*) names the frames retention
    never deletes; its parts add up to its total, in one unit. Collect, the Storage card, downloads
    and the logs write sizes by the pages' one byte rule (SI: Collect's 387.9 MB is now 407 MB,
    as Storage counts); the cap stays binary and reads *Max size (GiB)*, the line naming it and its
    SI size (*the 5 GiB limit (5.4 GB)*).
  - The Storage card's *Your data* total leaves out the export toolchain, the training environment
    and the runtimes this config does not load (each marked *rebuilt when needed*) and names their
    size beside it; `/v1/storage` gains `rebuilt_bytes` and a row's `rebuilt` (`data_bytes` is
    unchanged). Its rows sort by size, largest first, and the dataset row says it measures the
    whole folder. The bucket table says a frame can be kept for more than one bucket.
- Jobs live on the Jobs tab: one history of imports, auto-label runs, checks and training runs,
  the busy ones first with Pause, Resume, Finish now and Cancel, then the finished ones, newest
  first, filtered by kind or to the failed ones (`?kind=`, `?failed=1`, applied as you change them;
  the newest 25, then *Show 25 more* (`?shown=50`) or *Show all*). Pause, Cancel, Remove and the
  other row actions answer under the same filter.
  - A finished row is one line (kind, what, when it ended, the first sentence of its outcome and a
    warnings chip) with the rest of the outcome, its model, dataset, queued time, files and Log
    behind *More*, without the "done:" its State already says; a failed row's State is red and its
    line the cause and what to do. The Last line is cut at a clause, never in a word.
  - A training run's charts sit under its row (open while it trains, drawn when you open them; a
    finished run's show while its *More* is open).
  - Remove is in each finished row's menu, and Delete files in a failed or cancelled run's, both
    asking first, as on the Models tab.
  - Import, Auto-label and Train show one line about their jobs (*Last import: ...*, *Training run
    running: ...*) linking to them; the page reloads when that job ends. Auto-label's line also
    names a running overlap check, which Review starts.
  - The *Suggested next* line and the live list link a job to its row there (a refine check keeps
    its card on Refine). `GET /v1/train/summary`'s `job` gains `id`.
- The Models tab is one row per model: the model (with its family, date and status chips: default,
  night model or verifier of another model, not in config), the three held-out figures, speed and
  *Use as default*; the benchmark
  sentence, files, *Use as night model / verifier* and the training charts are under Details.
  The comparison now names "the default when it trained", which may no longer be the default.
  The card starts with *Current default: ...* (its night model and verifier, a link to its
  benchmark results), or says that the configured default is disabled or missing and what serves
  instead, if anything (that row: *default (disabled)*); a run never compared with the default
  links to the Benchmark page; its dataset warnings fold behind *N warnings*. A default whose
  results `benchmark.json` no longer holds but History still keeps links *N earlier runs on
  History* instead of saying it was never benchmarked; a run without a held-out benchmark says
  *No held-out score yet* (its group) and *no held-out score* (Details). The table fits its
  card, or becomes one card per run when the card is narrower than 40rem; it never scrolls sideways.
  *Make it the default* lands on the run's row with its Details open.
- Import, Auto-label, Refine and Train keep their main button in a bar at the bottom of the screen,
  with one line saying what it will do (on Train, the runs it queues, in place of the line above). Auto-label's Advanced options sit above its button and its
  class picker is the drop-down on every screen. Enter in a Train tab field still queues training,
  now because the saved folders' Remove buttons post a form of their own (no hidden duplicate button).
  A button that cannot act yet waits and its line says why: Import until a file, folder or URL and
  the licence (stated, for a video, and confirmed) are given, Queue training until there is a
  dataset and a model (*No dataset yet: export your reviewed frames first*), Collect's *Send to
  review* until a frame is ticked; without JS the buttons send and the server refuses. The
  Auto-label line names the folder and the order it takes frames in; the Refine line says how long
  a full check takes and that it changes no box.
- Collect and Refine: long explanations are one line with *More*; Refine's cards say what they are
  reading or counting instead of *Loading...*; frames whose label file does not read are one line
  (*1 label file could not be read*) with the errors under *Details*, without the `\\?\` path
  prefix. Empty tables link to the step that fills them. Collect's privacy note is informational
  and its *More* says what each frame keeps and when frames are deleted (and closes again). Collect's *Frames by detected class*
  counts `motorbike` and `motorcycle` (and other spellings of one class) as one row. The dataset
  check's report gains `left_out.unreadable_files`; those errors leave `warnings`.
- *Suggested next* continues past training: a finished model nobody uses is first *Benchmark it*
  (the Benchmark page), then *Make it the default* (its row on the Models tab).
  `GET /v1/train/summary` gains `unused_run` and `unused_benchmarked`; `next.key` gains
  `benchmark_model` (with `tab` `benchmark`). Those two show on Dataset, Train, Trained models and
  Jobs only; Collect, Import, Auto-label and Refine show no line for them.
- Train area fixes: a seed row of the Models tab's Comparison read *0.713EN—0.717* (now
  *0.713–0.717*); a refine check whose fold failed said it failed *while writing the report* (it
  now names the fold, its cause first, then what was still saved); the Train tab's model grid no
  longer cuts sizes off at desktop widths; licence and light / medium / heavy tags are chips; a
  field's example text reads as a hint; Collect's Save sits under the Advanced settings it also
  saves, with *applies when saved*; thumbnail captions and folder lists no longer break inside a
  word; Auto-label's labeler list shows whole names; a shown folder uses one kind of separator;
  *Training available on ...* starts with a capital.
- Home starts with *Ready*, or *Not ready* and why. It follows the default model, which alone
  answers Blue Iris's `/v1/vision/detection`, so it says *Not ready* while the default failed or still
  loads even when another model serves (`GET /v1/status` is unchanged). Then a banner says Blue Iris
  gets no detections and links the fix: the download the model waits for (Config > Resources) and
  *Auto download* when it is off, else the log and the model's row on Config > Models. A line under it
  (and the Usage text) says which Blue Iris it answers (`detection_clients`: this machine only and how
  to allow another, the local network, or the listed addresses), with the refused-callers banner
  beside it. A failed model's row is one line (*Failed: a download it needs is missing*) with its
  message and fix under *More*; *Running on* says how many models are loaded or why none is; the
  hardware and runtime details are behind *More*; the dataset line shows collected, to review and
  reviewed with the Train area's
  definitions and `?` terms. A stopped collection links the Storage card, as does *Disk use* under
  the hardware's *More*; the hardware line reads *auto would pick <device>*.
- Stats keeps each model's state to one line (its detail behind a `?`; a failed model links Home),
  explains *Fell back*, *Dropped* and *Queue* with a `?`, and says so when no model is enabled. Stats
  and Home's Models table become cards (with *Sort by*) when their box is narrower than the table, so
  neither scrolls sideways in a page with room, and the device name wraps instead of being cut.
  Home and Stats write a device as its spec with its index (`openvino:gpu.0`, `ort:cuda:0`), the
  adapter's name under it, as Config and the Benchmark do; *Running on* and Home's *OpenVINO
  devices* too. `/v1/stats` gains `deviceSpec` and `deviceDetail` (`device` stays the runtime's
  `GPU.0`, `executionProvider` the Blue Iris answer's). Test
  marks the models that are not loaded and says what Detect gets from the chosen one before you press
  it; its *Min confidence* field is now *Threshold*. Logs sets the server's log level apart from the
  view's filters, which act on the page only, counts *N of M events* while they hide some, and says
  *No warnings or errors in the last N events* when they hide all.
- Config > Models lists the enabled models first and the disabled ones behind *Show N disabled
  models* (their settings still save); *Running* shows for enabled models only; *Remove* moved into
  each row's "…" menu as *Remove and delete files…* with its confirm; the Threshold field's
  placeholder is the value alone, and the line under it says what empty means (*empty = 0.15 model
  default*); *Confidence per device* reads *Threshold per device*, the Device options' *best conf*
  reads *threshold*. A link to `/config#mrow-<name>` opens a disabled model's row. Its buttons read
  *Save models* and *Save models and restart* (the Server tab's *Save server settings*); a row menu
  is as wide as its words, and a card leaves out a label with nothing under it.
- Config has a fourth tab, *Accounts*, with the Accounts and API token cards (links to `#accounts`
  and `#admin-token` open it), so the Server tab's Save bar covers everything on its tab. Resources
  says *in use* for a runtime this server loaded and *next start* for the ONNX Runtime flavor the next
  start loads (instead of *installed active loaded*); a resource's *Remove* moved into the row's "…"
  menu as *Delete files…* (the export toolchain's keeps its name) with its confirm; the benchmark image
  sets' long descriptions show one line plus *More*; the Storage card writes every path one way (no
  `\\?\` prefix, one kind of slash). The same words reach `GET /v1/resources`' `state_text` /
  `remove_blocked` and `list-resources`: an update of a loaded runtime is *used at the next start*,
  a loaded runtime cannot be removed while *in use* (its fields are unchanged). The Server
  tab explains *Bind address*, *NMS IoU*, *Static-box suppression* and DNS rebinding with a `?`, and
  its long notes on allowed host names, folders and accounts are one line plus *More*.
- Benchmark Run keeps Start benchmark and the estimate at the window's foot, makes Your cameras'
  "reload for the numbers" a link while it counts, shows why a device cannot run under *More*, and
  a folder's red *Remove* is now *Remove from list* (the folder stays).
  Tune & save keeps Save in a bar at the window's foot with one line on what it replaces and where
  the model runs, says when the model is not enabled (with a link to its Config row; such a model
  is then never *in use* or said to run anywhere), counts misses and false alerts in one line from
  one source (objects in frames, boxes in frames, empty frames alerting; `GET /v1/benchmark/tune`
  grid points gain `missFrames`, `fpFrames` and `emptyAlerts`), and says how a pick was checked in
  plain words ("Checked on frames the pick never saw (5 rounds over 230 camera days)").
- Benchmark Compare words its headline from the server's new `headlineParts` (the best combo, exactly
  the ones not clearly different from it, the goal metric's range over them, their shared device):
  "m has the best F2 on openvino:gpu.0; 6 other models there are not clearly different (0.83 to
  0.87)", the ties listed under *Which ones* (`headline` stays the CLI's sentence). Column heads are
  short with a `?` (*F2*, *FA/100*, *Suggested threshold*), a shade marks columns past the table's
  edge, the step names wrap on phones instead of being cut, a best model that is not enabled gets a
  note linking its Config row, the default model with no row on the chosen images gets a note with
  *Run it*, the scatter's legend names devices by their spec (`openvino:gpu.0`, not `ov:gpu.0`), and
  a long *Not run on these images* list folds away.
- Benchmark History opens on the default model (else the model run last; `GET /v1/benchmark/history`
  gains `defaultModel`) and on its newest comparable pair of runs (`pairs`: the newest run against a
  comparable pinned baseline, else the newest two that compare), leaves out a column no run has a
  value in, names each run in the A / B lists by its devices first, then when and its images, says
  in one line why two runs do not compare (with no empty table under it), marks runs that do not
  compare with the newest *not comparable* (it was *other images*, also for a hardware or runtime
  change), says why the trend is empty and what to do (run the model on that device, or show p95),
  moves *Delete* into the row's "…" menu as *Delete run…* with its question, and calls the third
  trend *Saved threshold*.
- One word per thing on the pages: *threshold* is the score cut below which detections are dropped
  (Tune's slider, curve and table, *Save thresholds only*, the Benchmark step line *Threshold per
  device*, the Goal dialog, Images, the glossary, the flat-curve and cross-validation notes, a
  trained model's *Threshold per device* row), *confidence* stays a detection's own score. The Train
  runs preset *Night + IR* reads *Night and IR*. The notes in `GET /v1/benchmark/compare` and the
  flat-curve text of `GET /v1/benchmark/tune` change wording only; config keys, API fields and query
  values are unchanged.

### Fixed

- **D-FINE models trained here now load on `ort:cpu`.** transformers computes D-FINE's encoder
  position embedding in float64, and the export kept it as float64 `Range` / `Sin` / `Cos` nodes.
  ONNX Runtime 1.24.4 (the `cpu` flavor) has no float64 `Cos`, so the model failed to load there
  ("Could not find an implementation for Cos(7)") and the service fell back to the next device; the
  export's own check passed because the training environment's ONNX Runtime 1.32 has that kernel.
  The export now puts the embedding into the graph as a float32 constant (the tensor PyTorch uses;
  training is unchanged), and every transformers export (RT-DETRv2, D-FINE, RF-DETR) fails, naming
  the nodes, if a float64 tensor can still enter its graph. A D-FINE model trained before this fix
  keeps the float64 nodes (OpenVINO still runs it): train it again to use `ort:cpu`
  (a finished run deletes its checkpoint once the model is installed, and Retry export is only
  offered for failed runs). `ort:directml` and `ort:coreml` use 1.24.4 too and were not tested.

### Security
- Command line runs as administrator or root no longer load runtime libraries or start tools from a folder the service's account (or anyone but administrators and this account) can change: such a run refuses with the folder and the alternatives (S1d). Every command is classed by what it may load or start (an exhaustive `match`, so a new command has to choose), and a command that loads nothing stops with an "internal error" if it ever reaches a runtime load or tool start. An elevated run loads OpenVINO from exactly the folder it checked (the library the runtime finder picks), puts `cuda-libs` on the DLL search path only after it passed, and finds a system CUDA install by its files when the command loads nothing. On Windows the working folder also leaves the DLL search orders that do not follow the default (`SetDllDirectoryW("")`), and an elevated run that loads runtimes or runs tools has a `PATH` (its own and its tools') of only System32, the Windows folder, `Wbem`, Windows PowerShell, the runtime folders it checked and the CUDA folders that passed (found through the `PATH` it started with; a folder there that others can change is skipped with a warning, one `CUDA_PATH` names is refused); commands that load nothing keep theirs. An elevated run swaps in no staged update and restores no set-aside install, reads no compiled-model cache, checks a failed run's `work` before `train retry-export`, a system CUDA folder with the files directly in it and a junction or symbolic link above a checked folder by who may re-point it; on Unix the folder a missing path would be made in may not be writable by group or others, sticky or not.
- Admin pages, sign-in pages and `GET /v1/config` refuse a `Host` that is not an IP address, `localhost` or an `allowed_hosts` name (DNS rebinding, RR-S1). A page opened by a name such as `https://nas.local:32169` answers 403 until the name is in `allowed_hosts`.
- Accounts card on the Config page (Server tab): list the accounts, add, remove or unlock one, change your password (the account's other sessions end, this browser gets a new session id) and sign out everywhere; each asks for your current password, checked and limited like a sign-in, and a wrong one is counted against your account. The API token cannot change accounts.
- Web UI accounts: Argon2id passwords (15 to 128 characters, a common-password blocklist), server-side sessions in `__Host-` cookies (1 h idle, 12 h at most, ended on the server by Sign out), five wrong attempts a minute per address, a doubling per-account wait after 10 that reaches 15 minutes at 20 in a row (96 guesses a day while the count stays there; the owner's successful sign-in resets it, which gives a guesser about 20 quicker guesses again) and never disables the account, a deliberate departure from NIST SP 800-63B-4's disabling at 100 so that a guesser cannot lock the owner out (`user unlock` clears the wait; a `users.json` of a build that disabled at 100 loads as a plain wait and the next write drops `disabled`; the count stops at 99, so going back to such a build never finds an account disabled), device cookies so a guesser cannot lock out the account's owner: a browser that signed in before skips the wait until it has 10 wrong passwords of its own (attempts in flight included), so one stolen device cookie buys at most 10 guesses past the wait. A damaged accounts file closes sign-in and never reopens setup.
- The API token (256 bits in `<data root>/auth/admin-token`, moved there from `<data root>/admin-token`, `blue-onyx-prism admin-token [--rotate]`) is for scripts only, as `Authorization: Bearer` over HTTPS (RR-S4). Five wrong tokens a minute per address get 429, counted apart from passwords and per address only (never by IPv6 /64). Detection routes never need it.
- A metrics-only token for Prometheus: `blue-onyx-prism admin-token --metrics [--rotate] [--config <file>]` prints a second token (`<data root>/auth/metrics-token`, made by its first run) that opens `GET /prometheus` and nothing else; anywhere else it is a wrong token. The README's scrape config and the load test's memory sampler (`test-blue-onyx-prism --config`, `--token-file`) use it; diagnostics scrub it.
- The per-address limit of passwords and setup codes counts an IPv6 /64 together (10 a minute, 16 at most whatever order the addresses take turns in) only once its failures come from 4 or more addresses, so one host at its limit never blocks its neighbours; link-local addresses (and IPv4 aliases) always count one by one, so on the same link the per-account wait is the bound. One address holds or waits for at most all password-hashing slots but one; one more of it waits for its turn up to 2 seconds (then 503), so it cannot keep everyone else from signing in.
- CSRF over HTTPS: a state change must come from an `https://` page of the same origin; `Sec-Fetch-Site: same-site` (a plain-HTTP page of the same host) is refused.
- A request that carries `X-Forwarded-For`, `Forwarded` or `X-Real-IP` is never treated as this machine (the native file dialog, the token's rotation); a forwarded address outside the local network refuses the request.
- `download_dir`, `onnxruntime_dir` and `openvino_dir` can no longer be changed from the web UI (they choose libraries the service loads). Moving the data folder means editing the config file and restarting.
- One-off flags (`--force-cpu`, `--save-ref-image`) are no longer written to the config file.
- Uploads: 10 s read deadline, a per-address limit on bodies still arriving and a 1 GiB byte budget across in-flight uploads (503 `upload_budget`). Blue Iris's total request count is never capped.
- URL import refuses internal addresses and hosts: by name, after resolving, and again for every connection of the download, so a redirect, a playlist segment or a changed DNS answer cannot lead there. yt-dlp loads no plugins and starts no other program (ffmpeg, a JavaScript runtime). Before, it loaded plugins from `\etc\yt-dlp*` at the top of the drive, where any Windows account may create folders. The URL's user name, password, query and fragment no longer reach logs, titles, `imports.jsonl` or the provenance; for a site yt-dlp knows, the provenance keeps the page URL the site itself reports.
- DNS rebinding and the detection API: a POST that a browser sends is answered only under an IP address, `localhost` or an `allowed_hosts` name. Before, any web page opened on a PC of the network could send images there by pointing a name of its own at the server.
- Plain HTTP connections have limits (0.2.0 had none, so one device on the network could keep Blue Iris from getting answers): 256 to 2048 in total, following the in-flight cap and the process's open-file limit; 32 per address, more only for an address `detection_clients` allows; never more than half for one address; and 64 always kept for the server's own machine. The systemd unit sets `LimitNOFILE=4096:524288`.
- Detection answers, `/v1/status` and `/v1/status/updateavailable`, which every device on the network can call, no longer contain the text of internal errors (paths, library names, a proxy's address).
- A model's class file is never quoted in an error, and the web UI takes only `.yaml` / `.yml` files outside the program's own folders; errors in YOLO and COCO label files name the line only. Before, a signed-in user could read a part of another file through the error text.
- Review exports, import frames, model installs (by a retried export too) and benchmark reports refuse a folder inside the data folder's `auth`, `tools`, `openvino` or `onnxruntime`.
- Linux and macOS installers: what they make or change inside the data folder is done as the service's account, not as root, after the service and everything else of that account has ended. Handing over the files of an earlier account follows no link and leaves out a file that has another name outside the folder. Before, links planted in the folder by whoever controlled the service's account could make the installer change files elsewhere.
- `sudo blue-onyx-prism diagnostics` refuses a config or log folder of another account, whose links could put a file only root may read into the zip, and the zip is readable by the account that made it only.
- Commands run as root open the files of secrets and downloads without following links and set owner and permissions through the open file. On Windows an elevated command holds the `auth` and `tools\hf` folders while it sets their permissions, and an elevated command never ends leftover processes from the list in the data folder, which the service's account can write (as root only when the data folder is root's).
- The MSI runs its helper programs without a console window.
- Windows installer: protected ACL on the data folder, the service keeps only `SeChangeNotifyPrivilege`, and the firewall rule covers the local subnet on Domain and Private networks. After an upgrade, a PC on a Public network or Blue Iris on another subnet needs the manual rule in `packaging/windows/README.md`.
- Docker base images are pinned by digest; the Hugging Face token folder is protected on Windows.
- Models > Remove deletes only model files (`.onnx`, or `.xml` with its `.bin`, plus a `.yaml` classes file), and never a file inside `auth`, `tools`, `openvino` or `onnxruntime`, whatever the model entry names.
- Folder settings changed on the pages (saved images, logs, cache, models, the dataset, review and training folders) refuse the data folder's `auth`, `tools`, `openvino` and `onnxruntime` (being, holding or lying inside one), drive roots and system folders, and also `/`, `/var`, `/opt`, `/root`, `/home`, `/Users`, `C:\ProgramData` and `C:\Users` themselves. A config file that already names one still loads with a warning at start (so does a `training.dir` others may write in), and retention prunes nothing in a saved-image folder that is, holds or lies inside one of those four (elsewhere it deletes only the images the service saved). The file browser never lists or accepts the `auth` folder.
- Saved-image retention counts and deletes only the files the image writer makes (`<stem>_od.jpg` and its `<stem>.jpg`); other images in that folder are left alone. The writer keeps a running byte count (it prunes past `save_image_max_mb` without waiting for the 10-minute sweep, never in a protected folder) and stops saving below 1 GB free.
- `install_service.ps1` limits its firewall rules to the Domain and Private profiles, like the MSI's.
- The service refuses an `auth` or `auth/tls` folder that is a symlink or junction (on every OS): the HTTPS key and the accounts would be written wherever it points.
- The training folder gets a protected ACL when it is created. A folder that Everyone, Users, Authenticated Users or Interactive may write in (on Unix: world-writable) is refused; a drive without ACLs (exFAT, FAT32) is accepted with a warning.
- Dependencies: Pillow 13.0.0 for the benchmark helpers; rustix and pin-project-lite updated; the release job's checkout keeps no Git credentials; and the by-hand export steps install from the hashed lock.
- RF-DETR training loads its base checkpoint with `torch.load(weights_only=True)`: tensors, plain values and an `argparse.Namespace` only. A `--weights` file holding other Python objects is refused with a message saying how to re-save it, where it was loaded with pickle before.
- **Retry export** loads only a checkpoint that this installation's own training left. Loading a checkpoint can run code from it, so the data folder now keeps a list of the runs trained here (`.training-runs.json`) with the SHA-256 of what each failed run left. A retry is refused when a file was changed or added since, when the run finished or was cancelled, or when the training folder comes from another machine.
- The sign-in and first-account forms must arrive within 10 seconds. A client that sends one slower gets a 408 answer and its connection is closed, so slow senders cannot hold the HTTPS connections.

### Data safety
- Uninstalling keeps your dataset, reviewed labels and training runs. Removing them takes `REMOVEDATA=1`, `--purge` or `apt purge`; `KEEPDATA=1` wins. An installed 0.2.0 still uninstalls by its old rules: upgrade first, or pass `KEEPDATA=1`.
- Auto-label no longer reports Done after failed writes and no longer deletes the only copy of its proposals.
- A damaged `runs.json` or `tasks.json` moves to `.corrupt-<time>` instead of being overwritten; one bad byte no longer empties an index.
- A lost Cancel is fixed (a job read as Queued just as it started kept running).
- Exports are built hidden and appear only when complete, and report lost frames and unreadable folders. A label read error is an error, not "no objects".
- `<dataset root>/.labels.lock` covers label writes from the CLI and the service together; a write waits up to 30 s for a held lock, then goes on without it and logs a warning, so a stopped program that still holds the lock cannot block saving.
- An unavailable review folder is its own state on Review and the Train strip.
- Saving a frame, on the Review tab or from a script, no longer replaces a label file that cannot be read or that a newer version of Blue Onyx Prism wrote: the save is refused and says why. A damaged label file is kept beside the new one as `<stem>.labels.json.corrupt-<time>`. 0.2.0 replaced such files and kept no copy.
- A frame whose overlap suggestion had a very long explanation can be saved again.

### Reliability
- **ONNX Runtime downloads work again.** github.com/microsoft/onnxruntime has answered 404 since
  2026-11-18, so `setup-onnxruntime`, the Docker build and new installs failed. The versions are
  unchanged; the packages now come from Microsoft's signed NuGet packages. `cpu` / `coreml` (1.24.4)
  use `Microsoft.ML.OnnxRuntime` from nuget.org: 125 MB for every platform, against 7 to 74 MB for
  the old per-platform archives. `cuda` (CUDA 12; 1.31.1 then, 1.32.0 now, see Upgrading) uses
  `Microsoft.ML.OnnxRuntime.Gpu.Windows` / `.Gpu.Linux` from Microsoft's `onnxruntime-cuda-12` feed
  on `aiinfra.pkgs.visualstudio.com`: 291 MB on Windows, 446 MB on Linux. nuget.org's GPU
  packages are the CUDA 13 build, without GTX 10-series kernels. All sizes stay under the 500 MiB
  `allow_large_downloads` gate. Installs made
  from the old archives stay installed.
- **macOS 14 or later is now required.** The macOS ONNX Runtime library from nuget.org is built
  for macOS 14, so the macOS package refuses to install on older versions, and the menu bar app
  declares 14.0 as its minimum (was 12.0).
- A Windows MSI of the version already installed (a rebuilt one) now replaces it. Before, it was
  installed beside it, with two entries in *Settings > Apps*.
- The Windows MSI waits for the service to stop, and then for its process to end, before it
  replaces the program's files (up to 30 s for the stop and 60 s for the process; either one
  still going fails setup and leaves the installed version running). Only processes running as
  the service's account count, so another account's program of the same name cannot hold setup
  up: processes named `blue-onyx-prism-service.exe` whose token user is LocalService or the
  service's own SID (or cannot be read), and every process of `NT SERVICE\BlueOnyxPrismService`
  (an install stops when those cannot be listed). LocalService counts because versions up to 0.2.0
  ran the service as it, so one limit stays: another LocalService process of that name can hold an
  upgrade or repair for 60 s and then fail it. Without the wait, a repair with the service running
  replaced the files while the service was still exiting and took the CI machine down.
- An uninstall of the Windows MSI, from this version on, waits up to 60 s for the service's
  process to end before it deletes the program's files and, with `REMOVEDATA=1`, the data folder;
  it never fails for it. The old version's removal inside an upgrade waits so only when that old
  version already has this wait (this one and later); this version's install still waits before
  it copies its own files. Each of these waits gives up after 90 s in all, so a hung Windows
  Management Instrumentation can no longer hang setup, and a process of the service whose owner
  cannot be read counts as the service's.
- Detection no longer stops silently after a GPU reset: submit errors take the health path and the supervisor reloads the model (RR-R1).
- A model on a fallback device retries its better device (5 min to 1 h) and swaps only on success.
- A reload or restart keeps the old worker serving until the replacement is Ready; if the new load runs out of memory the old one retires and the load is tried again.
- An overload 503 drains the upload so the answer arrives; abandoned warm-up backends are freed by bounded reaper threads.
- A runtime that lost a listed file is no longer shown as installed and downloads again.
- A newer ONNX Runtime pin no longer fails the models that run on the installed flavor: with `auto_download: false`, an outdated installed flavor (e.g. CUDA 1.31.0 under the 1.31.1 pin) left every model planned on it `Failed` with "updates available, the installed versions keep working". It is now an update that blocks nothing. Only an installed CUDA build with no kernels for the GPU still blocks, and the message says why. A `Failed` message now names only what blocks that model.
- Dataset scans skip macOS AppleDouble files (`._<name>`) and `.DS_Store` from a folder copied off a Mac. They were read as damaged label files, flooding the debug log, and counted as frames and strays. Retention could also delete them. They are left on disk.
- The benchmark runs each model's own device by default; several GPUs need `confirm_gpus=1` (CLI: `--confirm-gpus`), a queue job refuses it, and a breadcrumb names the last device after a hang. An empty `benchmark.devices` no longer sweeps every device.
- An RF-DETR trained at a size other than its default (Nano 384, Small 512, ...) no longer fails at the export check ("the ONNX export's boxes and rfdetr's PyTorch model's disagree by 10.17 px" at 320): the check built rfdetr's reference model at the default size, which resized the trained position embeddings. The export itself was right. A run that failed this way before this version must be trained again (see Upgrading).
- A bug in the label lock (a lock held over 5 s was treated as broken) is fixed.
- The test suite no longer has the flaky races found in phase 4; CI installs Python and node explicitly so a skipped test fails instead of passing.

### Speed
- `GET /v1/review/next` answers from a background index on folders of 2,000 frames or more: 1.3-3.2 ms at 200,000 frames instead of 12 s by walking (measured on an M1; Windows and spinning disks not measured).
- Review walks canonicalize once per day folder and read on up to 4 threads.
- Mounted drives (`/Volumes`, `/media`, `/mnt`) are browsable folders.

### Storage
- A daily sweep removes rebuildable files only: cache folders unused for 60 days, CoreML rewrites and compiled models of gone models, finished train staging. Labels, datasets, exports, models and runs are never touched.
- `review-queue.jsonl` is compacted under a cross-process lock.
- Training history moves out of `runs.json` into `<run>/history.jsonl` (an old file migrates at start); progress is saved at most every 5 minutes, so a 300-epoch run writes about 1 MB instead of hundreds.
- Config > Resources has a Storage card: what is safe to clear and what is your data.
- The service logs at Info with a 14-day, 500 MB cap.

### GPU memory
- Free GPU memory is read live (NVML, DXGI, amdgpu sysfs; shown in `GET /v1/devices` `gpuMemory`, Prometheus and the model load line). Training, auto-label and import warn before they would starve a loaded model; a labeler that cannot fit the card at all is refused.
- ONNX Runtime CUDA: `kSameAsRequested` arena, optional `ort_gpu_mem_limit_mb`, one extra session only for the default model. SigLIP runs on the CPU in auto-label when other models use the GPU.

### Polling
- Pages poll through one helper: chained, nothing while the tab is hidden, backoff on errors. `/v1/train` with nothing new is 2.9 KB instead of 62 KB (and 19 KB instead of 1.2 MB with many runs); the benchmark page's run poll is about 0.7 KB instead of 441 KB.
- Config readers never wait for a save's fsync.

### Structure
- The COCO tables and name normalisation moved to `model/coco.rs` and `model/name.rs`, ending a module cycle; the review routes were split into smaller files. No behaviour change.
- The `overlap_live_boxes` field of `GET /v1/review/labels` fixes a relabelled twin being dropped from overlap suggestions (RR-T9); `overlap_live` stays for an old page.
- The verify lane reads a typed drop kind, not the message text; the Blue Iris answer is byte-identical.

### Documentation and release
- Privacy section in the README listing every outbound connection and how to turn each off; the default model's AGPL-3.0 license is stated plainly in the README and shown on the Config page's Resources list.
- `THIRD_PARTY_LICENSES.md` crate table is generated from `Cargo.lock` by `scripts/gen_third_party.py`; CI fails when it differs.
- `SECURITY.md`, issue templates and this changelog. Windows: 11 is tested, 10 22H2 should work and is untested.

## [0.2.0] - 2026-10-27

Previous release; its notes are on the
[GitHub release](https://github.com/patrickgods1/blue-onyx-prism/releases/tag/0.2.0).

## [0.1.0] - 2026-10-15

First tagged release.

[Unreleased]: https://github.com/patrickgods1/blue-onyx-prism/compare/0.3.1...HEAD
[0.3.1]: https://github.com/patrickgods1/blue-onyx-prism/compare/0.3.0...0.3.1
[0.3.0]: https://github.com/patrickgods1/blue-onyx-prism/compare/0.2.0...0.3.0
[0.2.0]: https://github.com/patrickgods1/blue-onyx-prism/compare/0.1.0...0.2.0
[0.1.0]: https://github.com/patrickgods1/blue-onyx-prism/releases/tag/0.1.0
