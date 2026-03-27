{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = [
    pkgs.piper-tts
    pkgs.sox
  ];
}
