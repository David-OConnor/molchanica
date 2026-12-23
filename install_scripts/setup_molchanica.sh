# This file sets up a Linux desktop entry, and moves the application into ~/molchanica.
#
# That one directory is the whole install: Molchanica resolves everything it writes relative to
# its own executable, so the preferences file, the cache of molecules downloaded from the web, the
# graphics pipeline cache, and the optional third-party tools installed from the Tools panel all
# end up beside the binary, rather than scattered across ~/.local/share and friends.

NAME_UPPER="Molchanica"
NAME="molchanica"
mpnn_converter="convert_mpnn_weights.py"

APP_DIR="$HOME/${NAME}"
DESKTOP_PATH="$HOME/.local/share/applications/${NAME}.desktop"

chmod +x $NAME

mkdir -p "$APP_DIR" "$(dirname "$DESKTOP_PATH")"

cp "$NAME" "$APP_DIR"
cp icon.png "$APP_DIR/icon.png"
if [ -f "$mpnn_converter" ]; then
  cp "$mpnn_converter" "$APP_DIR/$mpnn_converter"
else
  printf "Warning: %s was not found; native ProteinMPNN ΔΔG conversion will be skipped.\n" \
    "$mpnn_converter"
fi

# We create a .desktop file dynamically here; one fewer file to manage.
cat > "$DESKTOP_PATH" <<EOF
[Desktop Entry]
Name=${NAME_UPPER}
Exec=${APP_DIR}/${NAME}
Icon=${APP_DIR}/icon.png
# Molchanica finds its data next to its executable rather than through the working directory. Path
# is set only so that file dialogs open somewhere predictable.
Path=${APP_DIR}
Type=Application
Terminal=false
Categories=Development;Science;Biology;
Comment=Molecule and protein viewer
EOF

chmod +x "$DESKTOP_PATH"

# The full archive includes both runtime-loaded libraries.
for file in libcufft.so.12 libcuest.so.0 LICENSE-cuEST.txt; do
  if [ -f "./$file" ]; then
    cp "./$file" "$APP_DIR/$file" || exit 1
    printf "Copied %s to %s.\n" "$file" "$APP_DIR"
  fi
done

# Optional third-party tools are installed in-process from Molchanica's Tools panel. Each recipe
# keeps its environment and assets under $APP_DIR/process_executables, along with everything else.

printf "\nMoved the ${NAME_UPPER} executable and icon to ${APP_DIR}."
printf "\n\nEverything ${NAME_UPPER} writes stays in that one folder:"
printf "\n  molchanica_prefs.mca    preferences and per-molecule settings"
printf "\n  managed_molecules/      molecules downloaded or generated in the app"
printf "\n  gpu_cache/              the graphics pipeline cache"
printf "\n  process_executables/    optional third-party tools from the Tools panel"
printf "\n\nSet MOLCHANICA_DATA_DIR to keep them somewhere else, e.g. on another drive."
printf "\n\nYou can launch ${NAME_UPPER} through the GUI (e.g., search \"${NAME_UPPER}\") and/or add it to favorites.\n"
