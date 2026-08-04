# Solomon VRPTW benchmark subset

The files `C101.txt`, `R101.txt`, and `RC101.txt` are the standard 100-customer
Solomon VRPTW instances. They were obtained from the VRPTWController repository
linked by the 12th DIMACS Implementation Challenge:

- DIMACS source page: https://dimacs.rutgers.edu/index.php/programs/challenge/vrp/vrptw/
- Repository: https://github.com/laser-ufpb/VRPTWController
- Original benchmark and checked solutions: https://www.sintef.no/projectweb/top/vrptw/

The ProMeta experiments use their coordinate and time-window structures to
construct dynamic cafe-service instances. They do not claim to solve the
canonical Solomon fleet-sizing objective or compare against SINTEF best-known
route distances.
