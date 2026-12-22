// light is the command-line front end to the Light engine; see package
// light/cli for the commands.
package main

import (
	"os"

	"github.com/sushvibez/light/cli"
)

func main() { os.Exit(cli.Main(os.Args[1:])) }
