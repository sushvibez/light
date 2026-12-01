// light is the command-line front end to the Light engine; see package
// light/cli for the commands.
package main

import (
	"os"

	"light/cli"
)

func main() { os.Exit(cli.Main(os.Args[1:])) }
