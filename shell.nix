{
  pkgs ? import <nixpkgs> { }
}:

pkgs.mkShell {
  buildInputs = with pkgs; [
    gnumake
    (python3.withPackages (pp: with pp; [
      requests
      pyside6
      numpy
      pillow
      opencv-python
      nur.repos.milahu.python3.pkgs.stitching
    ]))
    nur.repos.milahu.python3.pkgs.stitching
  ];
}
